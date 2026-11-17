from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

from aimusic.compose.rhythm import fill
from aimusic.compose.types import ComposerConfig, DrumPhraseState, PhraseStepResult, PhraseWindow
from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey, random_unit
from aimusic.core.vocab import Vocabularies
from aimusic.decode import DRUM_PITCHES

EXTENDED_DRUM_PITCHES = {
    **DRUM_PITCHES,
    "ride": 51,
    "crash": 49,
    "tom_low": 45,
    "tom_mid": 47,
    "tom_high": 50,
}


def drum_engine(
    window: PhraseWindow,
    plan_slice: Any,
    *,
    state: DrumPhraseState,
    key: RNGKey,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
) -> PhraseStepResult:
    """Phrase-level drum generator playing planned kick/snare/hat patterns and phrase-end fills."""
    events: list[NoteEvent] = []
    k = key
    subbeats = window.subbeats
    step_ticks = ticks_per_beat // subbeats

    bar_beat_offset = window.start_beat

    for bar_idx, bar in enumerate(window.bars):
        total_steps = bar.beats * subbeats
        is_phrase_final_bar = (bar_idx == len(window.bars) - 1)

        # Check texture role for drums in this bar
        role = "groove"
        if plan_slice is not None and getattr(plan_slice, "texture", None):
            if not plan_slice.texture.is_active("drums", bar.index):
                bar_beat_offset += bar.beats
                continue
            role = plan_slice.texture.role_at("drums", bar.index)

        is_fill_bar = (is_phrase_final_bar and bar.boundary_lvl >= 2) or (role == "fill")

        if is_fill_bar:
            # Generate drum fill on final steps of the bar
            fill_type = "snare_roll" if bar.tension > 0.6 else "tom_run"
            fill_events, k = fill(total_steps, subbeats, fill_type, k.derive(f"fill/{bar.index}"))
            fill_step_set = set()
            for s, inst, vel in fill_events:
                fill_step_set.add(s)
                pitch = EXTENDED_DRUM_PITCHES.get(inst, 38)
                ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
                toff = ton + max(step_ticks // 2, 1)
                events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="drums"))

            # Keep light hat on earlier steps
            for s in range(0, max(0, total_steps - (subbeats * 2)), 2):
                ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
                toff = ton + max(step_ticks // 2, 1)
                events.append(NoteEvent(ton=ton, toff=toff, h=EXTENDED_DRUM_PITCHES["hat_closed"], v=0.35, track="drums"))
        else:
            # Normal groove bar: fetch planned patterns
            kick_pat = ()
            snare_pat = ()
            hat_pat = ()
            if plan_slice is not None and getattr(plan_slice, "drum_plan", None):
                kick_pat = plan_slice.drum_plan.kick_patterns.get(bar.index, ())
                snare_pat = plan_slice.drum_plan.snare_patterns.get(bar.index, ())
                hat_pat = plan_slice.drum_plan.hat_patterns.get(bar.index, ())

            # 1. Kick
            for s, val in enumerate(kick_pat):
                if val == 1:
                    ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
                    toff = ton + max(step_ticks // 2, 1)
                    vel = min(0.95, 0.65 + 0.3 * bar.tension)
                    events.append(NoteEvent(ton=ton, toff=toff, h=EXTENDED_DRUM_PITCHES["kick"], v=vel, track="drums"))

            # 2. Snare
            for s, val in enumerate(snare_pat):
                if val == 1:
                    ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
                    toff = ton + max(step_ticks // 2, 1)
                    vel = min(0.95, 0.70 + 0.25 * bar.tension)
                    events.append(NoteEvent(ton=ton, toff=toff, h=EXTENDED_DRUM_PITCHES["snare"], v=vel, track="drums"))

            # 3. Hats / Cymbals
            for s, val in enumerate(hat_pat):
                if val == 1:
                    ton = (bar_beat_offset * ticks_per_beat) + (s * step_ticks)
                    toff = ton + max(step_ticks // 2, 1)
                    is_accent = (s == 0) and bar.tension > 0.7
                    pitch = EXTENDED_DRUM_PITCHES["crash"] if is_accent else EXTENDED_DRUM_PITCHES["hat_closed"]
                    vel = min(0.90, 0.40 + 0.35 * bar.tension)
                    events.append(NoteEvent(ton=ton, toff=toff, h=pitch, v=vel, track="drums"))

        bar_beat_offset += bar.beats

    return PhraseStepResult(
        events=tuple(events),
        next_state=DrumPhraseState(),
        next_key=k,
    )
