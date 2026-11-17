from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

from aimusic.compose.bass import bass_engine
from aimusic.compose.chords import brass_engine, comping_engine, pad_engine
from aimusic.compose.drums import drum_engine
from aimusic.compose.humanize import humanize_events
from aimusic.compose.lead_sheet import lead_sheet_from_path
from aimusic.compose.melody import counter_engine, melody_engine
from aimusic.compose.plan import ComposerPlan, build_composer_plan
from aimusic.compose.refine import best_of_n, energy
from aimusic.compose.types import (
    BassState,
    ComposerConfig,
    CounterState,
    DrumPhraseState,
    LeadBar,
    MelodyState,
    PadState,
    PhraseGenerator,
    PhraseStepResult,
    PhraseWindow,
    VoicingState,
)
from aimusic.compose.windowing import split_phrases
from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.decode import _cleanup_events

RENDER_ORDER: tuple[str, ...] = (
    "drums",
    "bass",
    "comping",
    "lead",
    "counter",
    "pad",
    "brass",
)

ENGINES: Mapping[str, PhraseGenerator] = {
    "drums": drum_engine,
    "bass": bass_engine,
    "comping": comping_engine,
    "lead": melody_engine,
    "counter": counter_engine,
    "pad": pad_engine,
    "brass": brass_engine,
}

INITIAL_STATES: Mapping[str, Any] = {
    "drums": DrumPhraseState(),
    "bass": BassState(),
    "comping": VoicingState(),
    "lead": MelodyState(),
    "counter": CounterState(),
    "pad": PadState(),
    "brass": (),
}


def _run_track_phrases(
    track_name: str,
    phrases: Sequence[PhraseWindow],
    plan: ComposerPlan,
    *,
    key: RNGKey,
    initial_state: Any,
    generator: PhraseGenerator,
    cfg: ComposerConfig,
    vocabularies: Vocabularies,
    edo: int,
    ticks_per_beat: int,
) -> tuple[tuple[NoteEvent, ...], Any]:
    """Pure runner threading frozen state across phrases for one track."""
    events: list[NoteEvent] = []
    state = initial_state

    for phrase in phrases:
        sec_name = phrase.bars[0].section if phrase.bars else "default"
        phrase_key = key.derive(f"{track_name}/{sec_name}/{phrase.phrase_index}")
        step_result: PhraseStepResult = generator(
            phrase,
            plan,
            state=state,
            key=phrase_key,
            cfg=cfg,
            vocabularies=vocabularies,
            edo=edo,
            ticks_per_beat=ticks_per_beat,
        )
        events.extend(step_result.events)
        state = step_result.next_state

    return tuple(events), state


def compose_score(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    vocabularies: Vocabularies,
    sections: Optional[Sequence[Any]] = None,
    plan: Optional[Any] = None,
    cfg: Optional[ComposerConfig] = None,
    edo: int = 12,
    ticks_per_beat: int = 480,
    tempo_bpm: float = 120.0,
) -> tuple[Score, dict[str, Any]]:
    """Compose a multi-track score from a stitched BeatState path using phrase-level layered engines."""
    if not path:
        raise ValueError("path must not be empty.")

    resolved_cfg = ComposerConfig() if cfg is None else cfg

    # 1. Lead sheet & phrase windowing
    lead_sheet = lead_sheet_from_path(
        path,
        vocabularies=vocabularies,
        sections=sections,
        plan=plan,
        edo=edo,
    )
    phrases = split_phrases(
        lead_sheet,
        phrase_bars=resolved_cfg.phrase_bars,
        ticks_per_beat=ticks_per_beat,
        subbeats=resolved_cfg.subbeats,
    )

    # 2. Immutable plan computation
    composer_plan = build_composer_plan(
        lead_sheet,
        resolved_cfg,
        key.derive("composer_plan"),
        plan=plan,
    )

    # 3. Draft generation closure for best_of_n
    def generate_draft(draft_key: RNGKey) -> tuple[tuple[NoteEvent, ...], dict[str, Any]]:
        draft_events: list[NoteEvent] = []
        for track in RENDER_ORDER:
            # Check if this track is active anywhere in the texture
            if any(composer_plan.texture.is_active(track, b.index) for b in lead_sheet):
                engine = ENGINES[track]
                init_state = INITIAL_STATES[track]
                track_key = draft_key.derive(f"track/{track}")
                tr_events, _ = _run_track_phrases(
                    track,
                    phrases,
                    composer_plan,
                    key=track_key,
                    initial_state=init_state,
                    generator=engine,
                    cfg=resolved_cfg,
                    vocabularies=vocabularies,
                    edo=edo,
                    ticks_per_beat=ticks_per_beat,
                )
                draft_events.extend(tr_events)
        return tuple(draft_events), {}

    # 4. Refinement: Best-of-N selection
    best_events, energy_terms = best_of_n(
        generate_draft,
        n=resolved_cfg.drafts,
        key=key.derive("best_of_n"),
        lead=lead_sheet,
        plan=composer_plan,
    )

    # 5. Humanization
    first_groove = lead_sheet[0].groove if lead_sheet else "straight"
    humanized_events = humanize_events(
        best_events,
        humanize_amount=resolved_cfg.humanize,
        key=key.derive("humanize"),
        groove_family=first_groove,
        tempo_bpm=tempo_bpm,
        ticks_per_beat=ticks_per_beat,
    )

    cleaned_events = _cleanup_events(humanized_events)

    # 6. Build Score
    score = Score(
        note_events=cleaned_events,
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=tempo_bpm,
    )

    diagnostics = {
        "lead_sheet_bars": len(lead_sheet),
        "phrases_count": len(phrases),
        "texture_roles": {t: list(roles) for t, roles in composer_plan.texture.roles.items()},
        "active_tracks_per_bar": list(composer_plan.texture.active_counts),
        "energy_terms": energy_terms,
    }

    return score, diagnostics
