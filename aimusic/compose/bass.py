from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

from aimusic.compose.types import BassState, ComposerConfig, LeadBar, PhraseStepResult, PhraseWindow
from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey, random_unit
from aimusic.core.vocab import Vocabularies
from aimusic.decode import _nearest_pitch
from aimusic.theory.tonal import chord_pitch_classes, get_fifth_steps

BASS_REGISTER = (28, 55)


def bass_engine(
    window: PhraseWindow,
    plan_slice: Any,
    *,
    state: BassState,
    key: RNGKey,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
) -> PhraseStepResult:
    """Phrase-level bass generator locking to the planned kick pattern and voice leading into roots."""
    events: list[NoteEvent] = []
    curr_pitch = state.prev_pitch
    k = key

    # Subbeat timing
    subbeats = window.subbeats
    step_ticks = ticks_per_beat // subbeats

    # Determine bar starting beat in piece
    bar_beat_offset = window.start_beat

    for bar_idx, bar in enumerate(window.bars):
        total_steps = bar.beats * subbeats
        # Retrieve planned kick pattern for this bar from plan_slice.drum_plan
        bar_kick_pattern: tuple[int, ...] = ()
        if plan_slice is not None and getattr(plan_slice, "drum_plan", None):
            bar_kick_patterns = getattr(plan_slice.drum_plan, "kick_patterns", {})
            bar_kick_pattern = bar_kick_patterns.get(bar.index, ())

        if not bar_kick_pattern or len(bar_kick_pattern) != total_steps:
            # Fallback anchor: downbeat + 3rd beat or every other beat
            fallback = [0] * total_steps
            for b in range(0, bar.beats, 2):
                fallback[b * subbeats] = 1
            bar_kick_pattern = tuple(fallback)

        # Style selection per bar based on tension
        # styles: root, root_fifth, octave_pump, walking, syncopated
        if bar.tension < 0.35:
            style = "root"
        elif bar.tension < 0.65:
            style = "root_fifth"
        elif bar.tension < 0.8:
            style = "syncopated"
        else:
            style = "octave_pump"

        # Determine target pitch classes for chord spans in this bar
        # Find next chord root for voice-leading approach into the next bar
        next_root_pc: Optional[int] = None
        if bar_idx + 1 < len(window.bars):
            next_bar = window.bars[bar_idx + 1]
            if next_bar.chords:
                next_root_pc = next_bar.chords[0].root_pc
        elif window.next_bar is not None and window.next_bar.chords:
            next_root_pc = window.next_bar.chords[0].root_pc

        onsets = [s for s, val in enumerate(bar_kick_pattern) if val == 1]
        if not onsets:
            onsets = [0]

        fifth_interval = get_fifth_steps(edo)

        for i, s in enumerate(onsets):
            rel_beat = s // subbeats
            # Find the active chord span at this beat
            chord = bar.chords[0]
            for c_span in bar.chords:
                if c_span.start_beat <= rel_beat < c_span.start_beat + c_span.length:
                    chord = c_span
                    break

            root_pc = chord.root_pc % edo
            chord_pcs = tuple(sorted(chord_pitch_classes(root_pc, chord.quality, edo)))

            # Determine target pitch class for this note
            is_downbeat = (s == 0)
            is_bar_final = (i == len(onsets) - 1)

            target_pc = root_pc
            if is_bar_final and next_root_pc is not None and len(onsets) > 2:
                # Approach note: chromatic or scalar step into next root
                target_pc = (next_root_pc - 1) % edo
            elif is_downbeat:
                target_pc = root_pc
            elif style == "root_fifth":
                target_pc = (root_pc + fifth_interval) % edo
            elif style == "octave_pump":
                target_pc = root_pc
            elif style == "syncopated":
                u_pc, k = random_unit(k)
                target_pc = (root_pc + fifth_interval) % edo if u_pc < 0.5 else root_pc
            else:
                target_pc = root_pc

            # Choose pitch fitting into BASS_REGISTER
            note_pitch = _nearest_pitch(curr_pitch, (target_pc,), BASS_REGISTER, edo)
            if style == "octave_pump" and not is_downbeat and curr_pitch is not None:
                # Alternate octave if it fits in register
                octave_cand = note_pitch + edo if note_pitch + edo <= BASS_REGISTER[1] else note_pitch - edo
                if BASS_REGISTER[0] <= octave_cand <= BASS_REGISTER[1]:
                    note_pitch = octave_cand

            curr_pitch = note_pitch

            # Duration calculation: hold until next kick onset or end of beat/bar
            if i + 1 < len(onsets):
                next_step = onsets[i + 1]
                dur_steps = next_step - s
            else:
                dur_steps = total_steps - s
            dur_ticks = max(step_ticks // 2, dur_steps * step_ticks - 20)

            # Timing
            ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
            toff = ton + dur_ticks

            # Velocity scales with tension and metric weight
            weight = 1.0 if s == 0 else (0.85 if s % subbeats == 0 else 0.7)
            vel = min(0.95, max(0.4, 0.45 + 0.4 * bar.tension * weight))

            events.append(
                NoteEvent(
                    ton=ton,
                    toff=toff,
                    h=note_pitch,
                    v=vel,
                    track="bass",
                )
            )

        bar_beat_offset += bar.beats

    return PhraseStepResult(
        events=tuple(events),
        next_state=BassState(prev_pitch=curr_pitch, last_style=state.last_style),
        next_key=k,
    )
