from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

from aimusic.compose.types import (
    ComposerConfig,
    LeadBar,
    PadState,
    PhraseStepResult,
    PhraseWindow,
    VoicingState,
)
from aimusic.compose.voicing import choose_voicings
from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey, random_unit
from aimusic.core.vocab import Vocabularies

COMPING_REGISTER = (48, 76)
PAD_REGISTER = (40, 72)
BRASS_REGISTER = (55, 84)


def comping_engine(
    window: PhraseWindow,
    plan_slice: Any,
    *,
    state: VoicingState,
    key: RNGKey,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
) -> PhraseStepResult:
    """Phrase-level comping generator using FFBS voice leading and rhythmic groove styles."""
    events: list[NoteEvent] = []
    k = key
    subbeats = window.subbeats
    step_ticks = ticks_per_beat // subbeats

    # Collect all chord spans across the phrase
    all_spans = []
    for bar in window.bars:
        for c in bar.chords:
            all_spans.append(c)

    voicings_seq, k = choose_voicings(
        all_spans,
        initial_voicing=state.prev_voicing,
        register=COMPING_REGISTER,
        edo=edo,
        temperature=cfg.temperature,
        key=k.derive("voicings"),
    )

    span_idx = 0
    bar_beat_offset = window.start_beat

    for bar in window.bars:
        role = "groove"
        if plan_slice is not None and getattr(plan_slice, "texture", None):
            if not plan_slice.texture.is_active("comping", bar.index):
                span_idx += len(bar.chords)
                bar_beat_offset += bar.beats
                continue
            role = plan_slice.texture.role_at("comping", bar.index)

        total_steps = bar.beats * subbeats

        for c_span in bar.chords:
            active_voicing = voicings_seq[span_idx] if span_idx < len(voicings_seq) else ()
            span_idx += 1
            if not active_voicing:
                continue

            span_start_beat = bar_beat_offset + c_span.start_beat
            span_beat_len = c_span.length

            if role == "stab":
                # Short chord stab on offbeats
                for b in range(span_beat_len):
                    ton = (span_start_beat + b) * ticks_per_beat + (step_ticks * 2)
                    toff = ton + max(step_ticks, ticks_per_beat // 4)
                    vel = min(0.92, 0.55 + 0.35 * bar.tension)
                    for pitch in active_voicing:
                        events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="comping"))
            elif role == "arp":
                # Arpeggiate voices across the span
                steps_in_span = span_beat_len * subbeats
                for s in range(0, steps_in_span, 2):
                    pitch = active_voicing[(s // 2) % len(active_voicing)]
                    ton = (span_start_beat * ticks_per_beat) + (s * step_ticks)
                    toff = ton + max(step_ticks * 2 - 20, 1)
                    vel = min(0.85, 0.45 + 0.35 * bar.tension)
                    events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="comping"))
            elif role == "pulse":
                # Steady rhythmic pulse on each beat
                for b in range(span_beat_len):
                    ton = (span_start_beat + b) * ticks_per_beat
                    toff = ton + max(step_ticks * 2, ticks_per_beat // 2)
                    vel = min(0.80, 0.40 + 0.30 * bar.tension)
                    for pitch in active_voicing:
                        events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="comping"))
            else:  # 'groove' / 'block'
                # Syncopated Charleston or backbeat groove pattern
                onsets_in_span = [0]
                if span_beat_len >= 2:
                    onsets_in_span.append(step_ticks * 3)  # Syncopated hit
                for onset_tick in onsets_in_span:
                    ton = (span_start_beat * ticks_per_beat) + onset_tick
                    toff = ton + max(ticks_per_beat // 2, ticks_per_beat * span_beat_len - onset_tick - 40)
                    vel = min(0.90, 0.50 + 0.35 * bar.tension)
                    for pitch in active_voicing:
                        events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="comping"))

        bar_beat_offset += bar.beats

    last_voicing = voicings_seq[-1] if voicings_seq else ()
    return PhraseStepResult(
        events=tuple(events),
        next_state=VoicingState(prev_voicing=last_voicing, last_style=state.last_style),
        next_key=k,
    )


def pad_engine(
    window: PhraseWindow,
    plan_slice: Any,
    *,
    state: PadState,
    key: RNGKey,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
) -> PhraseStepResult:
    """Phrase-level pad / sustained strings generator holding voicings across harmonic spans."""
    events: list[NoteEvent] = []
    k = key

    all_spans = []
    for bar in window.bars:
        for c in bar.chords:
            all_spans.append(c)

    voicings_seq, k = choose_voicings(
        all_spans,
        initial_voicing=state.prev_voicing,
        register=PAD_REGISTER,
        edo=edo,
        temperature=cfg.temperature,
        key=k.derive("pad_voicings"),
    )

    span_idx = 0
    bar_beat_offset = window.start_beat

    for bar in window.bars:
        is_active = True
        if plan_slice is not None and getattr(plan_slice, "texture", None):
            is_active = plan_slice.texture.is_active("pad", bar.index)

        if not is_active:
            span_idx += len(bar.chords)
            bar_beat_offset += bar.beats
            continue

        for c_span in bar.chords:
            active_voicing = voicings_seq[span_idx] if span_idx < len(voicings_seq) else ()
            span_idx += 1
            if not active_voicing:
                continue

            span_start_beat = bar_beat_offset + c_span.start_beat
            ton = span_start_beat * ticks_per_beat
            toff = ton + (c_span.length * ticks_per_beat)
            vel = min(0.85, max(0.35, 0.38 + 0.40 * bar.tension))

            # Emit pad chord
            for pitch in active_voicing:
                events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="pad"))

        bar_beat_offset += bar.beats

    last_voicing = voicings_seq[-1] if voicings_seq else ()
    return PhraseStepResult(
        events=tuple(events),
        next_state=PadState(prev_voicing=last_voicing),
        next_key=k,
    )


def brass_engine(
    window: PhraseWindow,
    plan_slice: Any,
    *,
    state: Any,
    key: RNGKey,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
) -> PhraseStepResult:
    """Phrase-level brass accent generator answering on accents and boundary cadences."""
    events: list[NoteEvent] = []
    k = key
    subbeats = window.subbeats
    step_ticks = ticks_per_beat // subbeats

    all_spans = []
    for bar in window.bars:
        for c in bar.chords:
            all_spans.append(c)

    voicings_seq, k = choose_voicings(
        all_spans,
        initial_voicing=(),
        register=BRASS_REGISTER,
        edo=edo,
        temperature=cfg.temperature,
        key=k.derive("brass_voicings"),
    )

    span_idx = 0
    bar_beat_offset = window.start_beat

    for bar in window.bars:
        is_active = False
        if plan_slice is not None and getattr(plan_slice, "texture", None):
            is_active = plan_slice.texture.is_active("brass", bar.index)

        if not is_active:
            span_idx += len(bar.chords)
            bar_beat_offset += bar.beats
            continue

        for c_span in bar.chords:
            active_voicing = voicings_seq[span_idx] if span_idx < len(voicings_seq) else ()
            span_idx += 1
            if not active_voicing:
                continue

            # Brass stab on downbeat or phrase boundary accent
            if bar.boundary_lvl >= 1 or bar.tension >= 0.7:
                ton = (bar_beat_offset + c_span.start_beat) * ticks_per_beat
                toff = ton + max(step_ticks * 2, ticks_per_beat // 2)
                vel = min(0.96, 0.60 + 0.35 * bar.tension)
                # Play upper voices of the brass voicing
                for pitch in active_voicing[-3:]:
                    events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="brass"))

        bar_beat_offset += bar.beats

    return PhraseStepResult(
        events=tuple(events),
        next_state=(),
        next_key=k,
    )
