from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

from aimusic.compose.motifs import op_invert, op_retrograde, op_sequence
from aimusic.compose.types import (
    ComposerConfig,
    CounterState,
    LeadBar,
    MelodyState,
    PhraseStepResult,
    PhraseWindow,
)
from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey, random_unit
from aimusic.core.vocab import Vocabularies
from aimusic.decode import _nearest_pitch
from aimusic.theory.tonal import chord_pitch_classes

LEAD_REGISTER = (64, 96)
COUNTER_REGISTER = (55, 84)


def melody_engine(
    window: PhraseWindow,
    plan_slice: Any,
    *,
    state: MelodyState,
    key: RNGKey,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
) -> PhraseStepResult:
    """Phrase-level melody generator driven by the lead rhythm plan, motif operators, and scale DP."""
    events: list[NoteEvent] = []
    curr_pitch = state.prev_pitch
    k = key
    subbeats = window.subbeats
    step_ticks = ticks_per_beat // subbeats

    # Check motif plan for this phrase
    motif_occ = None
    if plan_slice is not None and getattr(plan_slice, "motif_plan", None):
        for bar in window.bars:
            occ = plan_slice.motif_plan.get_occurrence(bar.index)
            if occ is not None:
                motif_occ = occ
                break

    bar_beat_offset = window.start_beat

    for bar_idx, bar in enumerate(window.bars):
        total_steps = bar.beats * subbeats
        is_phrase_final_bar = (bar_idx == len(window.bars) - 1)

        # Retrieve planned lead skeleton from plan_slice.lead_rhythm_plan
        bar_onsets: list[int] = []
        if plan_slice is not None and getattr(plan_slice, "lead_rhythm_plan", None):
            bar_skeletons = getattr(plan_slice.lead_rhythm_plan, "skeletons", {})
            bar_onsets = list(bar_skeletons.get(bar.index, ()))

        if not bar_onsets:
            # Fallback skeleton: strong beats with breathing rests
            bar_onsets = [0, subbeats * 2] if total_steps >= 8 else [0]

        # Motif influence
        motif_def = None
        if motif_occ is not None and plan_slice is not None:
            motif_def = plan_slice.motif_plan.definitions.get(motif_occ.motif_name)

        scale_pcs = bar.scale_pcs if bar.scale_pcs else tuple(range(edo))

        for i, s in enumerate(bar_onsets):
            rel_beat = s // subbeats
            # Active chord
            chord = bar.chords[0]
            for c_span in bar.chords:
                if c_span.start_beat <= rel_beat < c_span.start_beat + c_span.length:
                    chord = c_span
                    break

            chord_pcs = tuple(sorted(chord_pitch_classes(chord.root_pc, chord.quality, edo)))

            is_phrase_end_note = (is_phrase_final_bar and i == len(bar_onsets) - 1)

            # Determine target pitch class
            target_pc = chord.root_pc
            if is_phrase_end_note and bar.cadence:
                if bar.cadence == "authentic":
                    # Resolve to root or 3rd
                    target_pc = chord.root_pc
                elif bar.cadence == "half":
                    # Rest on 5th or 2nd scale degree
                    fifth = (chord.root_pc + round(7 * edo / 12)) % edo
                    target_pc = fifth
            elif motif_def is not None and i < len(motif_def.intervals):
                # Apply motif interval
                iv = motif_def.intervals[i]
                if motif_occ.operator_name == "invert":
                    iv = -iv
                elif motif_occ.operator_name == "sequence":
                    iv += motif_occ.operator_param
                target_pc = (chord.root_pc + iv) % edo
            elif i % 2 == 0 and chord_pcs:
                # Strong beat: emit chord tone
                target_pc = chord_pcs[i % len(chord_pcs)]
            else:
                # Passing tone from scale
                target_pc = scale_pcs[(chord.root_pc + i) % len(scale_pcs)]

            # Choose pitch in LEAD_REGISTER minimizing leap from curr_pitch
            note_pitch = _nearest_pitch(curr_pitch, (target_pc,), LEAD_REGISTER, edo)
            curr_pitch = note_pitch

            # Duration
            if i + 1 < len(bar_onsets):
                dur_steps = bar_onsets[i + 1] - s
            else:
                # Long hold at phrase end
                dur_steps = total_steps - s if is_phrase_final_bar else max(2, total_steps - s)
            dur_ticks = max(step_ticks, dur_steps * step_ticks - 30)

            ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
            toff = ton + dur_ticks

            # Expressive velocity
            vel = min(0.96, max(0.48, 0.52 + 0.38 * bar.tension))

            events.append(
                NoteEvent(
                    ton=ton,
                    toff=toff,
                    h=note_pitch,
                    v=vel,
                    track="lead",
                )
            )

        bar_beat_offset += bar.beats

    return PhraseStepResult(
        events=tuple(events),
        next_state=MelodyState(prev_pitch=curr_pitch),
        next_key=k,
    )


def counter_engine(
    window: PhraseWindow,
    plan_slice: Any,
    *,
    state: CounterState,
    key: RNGKey,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
) -> PhraseStepResult:
    """Phrase-level counter-melody placed in the rests/gaps of the lead rhythm skeleton."""
    events: list[NoteEvent] = []
    curr_pitch = state.prev_pitch
    k = key
    subbeats = window.subbeats
    step_ticks = ticks_per_beat // subbeats

    bar_beat_offset = window.start_beat

    for bar in window.bars:
        total_steps = bar.beats * subbeats

        # Retrieve planned lead skeleton to find gaps
        lead_onsets = set()
        if plan_slice is not None and getattr(plan_slice, "lead_rhythm_plan", None):
            bar_skeletons = getattr(plan_slice.lead_rhythm_plan, "skeletons", {})
            lead_onsets = set(bar_skeletons.get(bar.index, ()))

        # Find available gaps in the bar (at least 2 subbeats away from lead onsets)
        gap_steps = [
            s for s in range(0, total_steps, 2)
            if s not in lead_onsets and (s - 1) not in lead_onsets
        ]

        if not gap_steps:
            bar_beat_offset += bar.beats
            continue

        scale_pcs = bar.scale_pcs if bar.scale_pcs else tuple(range(edo))

        # Select a couple of gap onsets for counter-phrasing
        for s in gap_steps[:2]:
            rel_beat = s // subbeats
            chord = bar.chords[0]
            for c_span in bar.chords:
                if c_span.start_beat <= rel_beat < c_span.start_beat + c_span.length:
                    chord = c_span
                    break

            # Contrary motion at 3rd or 6th above chord root
            interval_3rd = round(4 * edo / 12) if chord.quality not in ("min", "dim") else round(3 * edo / 12)
            interval_6th = round(9 * edo / 12)
            u, k = random_unit(k)
            chosen_interval = interval_3rd if u < 0.6 else interval_6th
            target_pc = (chord.root_pc + chosen_interval) % edo

            note_pitch = _nearest_pitch(curr_pitch, (target_pc,), COUNTER_REGISTER, edo)
            curr_pitch = note_pitch

            dur_ticks = max(step_ticks, 2 * step_ticks - 25)
            ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
            toff = ton + dur_ticks
            vel = min(0.85, max(0.40, 0.45 + 0.35 * bar.tension))

            events.append(
                NoteEvent(
                    ton=ton,
                    toff=toff,
                    h=note_pitch,
                    v=vel,
                    track="counter",
                )
            )

        bar_beat_offset += bar.beats

    return PhraseStepResult(
        events=tuple(events),
        next_state=CounterState(prev_pitch=curr_pitch),
        next_key=k,
    )
