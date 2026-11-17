from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import (
    Generic,
    Iterable,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
)

_logger = logging.getLogger(__name__)

from aimusic.core.config import DecodeConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey, allocate_named_keys, random_unit
from aimusic.core.vocab import (
    ChordToken,
    GrooveToken,
    Vocabularies,
    validate_vocabulary_compatibility,
)
from aimusic.theory.tonal import chord_pitch_classes, get_fifth_steps, pc


DEFAULT_TICKS_PER_BEAT = 480
DRUM_PITCHES = {
    "kick": 36,
    "snare": 38,
    "hat_closed": 42,
    "hat_open": 46,
}


# ---------------------------------------------------------------------------
# REQ-11: pure state/window/RNG track-generator contract.
#
# Each track generator (`gen_bass`, `gen_comping`, `gen_lead`, `gen_drums`)
# is a pure function of exactly:
#   - `state`          the current beat's structural BeatState,
#   - `window`         read-only local context (prev/next states, section),
#   - `decoder_state`  explicit per-track memory (voice-leading, motif, ...),
#   - `key`            an RNGKey scoped to this track's own stream,
#   - `decode_config` / `vocabularies` / `edo` / `ticks_per_beat`.
# It returns a `TrackStepResult`: the events for that one beat, the next
# decoder state, and the advanced key. No track generator loops over a path,
# mutates shared/closure state, or reads another track's state or key.
# Composition into full-path tracks (looping + windowing + decoder-state
# threading) lives entirely in `_run_track`, below.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeatWindow:
    """Read-only local context around one beat in a path.

    `beat_index` / `total_beats` give position; `prev_state` / `next_state`
    are the immediate structural neighbors (``None`` at a path boundary);
    `is_first_beat` / `is_last_beat` / `is_phrase_start` / `is_phrase_end`
    summarize section context so a generator never needs the whole path to
    know where it sits in it.
    """

    beat_index: int
    total_beats: int
    prev_state: Optional[BeatState]
    next_state: Optional[BeatState]
    is_first_beat: bool
    is_last_beat: bool
    is_phrase_start: bool
    is_phrase_end: bool
    section_name: Optional[str] = None
    target_tension: Optional[float] = None
    scale_pitch_classes: Tuple[int, ...] = ()
    track_tensions: Tuple[Tuple[str, float], ...] = ()


@dataclass(frozen=True)
class BassDecoderState:
    """Explicit voice-leading memory for `gen_bass`."""

    prev_pitch: Optional[int] = None


@dataclass(frozen=True)
class CompingDecoderState:
    """Explicit voicing memory for `gen_comping`."""

    previous_voicing: Tuple[int, ...] = ()


@dataclass(frozen=True)
class LeadDecoderState:
    """Explicit voice-leading memory for `gen_lead`."""

    prev_pitch: Optional[int] = None


@dataclass(frozen=True)
class DrumDecoderState:
    """Reserved per-track memory for phrase-aware drum fills."""


DecoderStateT = TypeVar("DecoderStateT")


@dataclass(frozen=True)
class TrackStepResult(Generic[DecoderStateT]):
    """One beat's output from a pure track generator."""

    events: Tuple[NoteEvent, ...]
    decoder_state: DecoderStateT
    key: RNGKey


class TrackGenerator(Protocol[DecoderStateT]):
    """Shared per-beat contract every track generator implements."""

    def __call__(
        self,
        state: BeatState,
        window: BeatWindow,
        *,
        decoder_state: DecoderStateT,
        key: RNGKey,
        decode_config: DecodeConfig,
        vocabularies: Vocabularies,
        edo: int,
        ticks_per_beat: int,
    ) -> TrackStepResult[DecoderStateT]:
        ...


def interpolate_arc(arc: Sequence[float], position: float) -> float:
    """Interpolate a value along a tension arc for a normalized position in [0, 1]."""
    if not arc:
        return 0.5
    if len(arc) == 1:
        return float(arc[0])
    scaled = position * (len(arc) - 1)
    left = math.floor(scaled)
    fraction = scaled - left
    return float(arc[left] * (1.0 - fraction) + arc[min(left + 1, len(arc) - 1)] * fraction)


def _build_windows(states: Sequence[BeatState],
                   sections: Optional[Sequence[object]] = None,
                   scale_pitch_classes: Sequence[int] = ()) -> Tuple[BeatWindow, ...]:
    total = len(states)
    windows = []
    for beat_index, state in enumerate(states):
        prev_state = states[beat_index - 1] if beat_index > 0 else None
        next_state = states[beat_index + 1] if beat_index + 1 < total else None
        section = next((item for item in sections or ()
                        if item.start_time <= beat_index < item.end_time), None)
        target_tension = None
        track_tensions = []
        if section is not None:
            span = max(1, section.end_time - section.start_time - 1)
            position = (beat_index - section.start_time) / span
            arc = tuple(section.target_tension_arc)
            if arc:
                target_tension = interpolate_arc(arc, position)
            for track_name, track_arc in getattr(section, "track_tension_arcs", ()):
                t_arc = tuple(track_arc)
                if not t_arc:
                    continue
                track_tensions.append((track_name, interpolate_arc(t_arc, position)))
        windows.append(
            BeatWindow(
                beat_index=beat_index,
                total_beats=total,
                prev_state=prev_state,
                next_state=next_state,
                is_first_beat=beat_index == 0,
                is_last_beat=beat_index == total - 1,
                is_phrase_start=state.boundary_lvl > 0 and prev_state is None,
                is_phrase_end=state.boundary_lvl > 0 and next_state is None,
                section_name=None if section is None else section.name,
                target_tension=target_tension,
                scale_pitch_classes=tuple(scale_pitch_classes),
                track_tensions=tuple(track_tensions),
            )
        )
    return tuple(windows)


def _activation_unit(
    key: RNGKey, decode_config: DecodeConfig, window: BeatWindow
) -> Tuple[float, RNGKey]:
    """Per-beat activation draw in [0, 1), plus the advanced key.

    `decode_config.deterministic_activation=True` (the default) reproduces
    the original beat-index-hash policy exactly -- a fixed policy that still
    advances the key once per beat. Setting it False draws a genuine random
    unit from `key` instead: the seam where a probabilistic activation
    policy plugs in without touching any `gen_*` call site.
    """
    if decode_config.deterministic_activation:
        return ((window.beat_index * 37) % 100) / 100.0, key.next_key()
    return random_unit(key)


def _run_track(
    states: Sequence[BeatState],
    windows: Sequence[BeatWindow],
    *,
    key: RNGKey,
    initial_decoder_state: DecoderStateT,
    generator: TrackGenerator[DecoderStateT],
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int,
    ticks_per_beat: int,
) -> Tuple[Tuple[NoteEvent, ...], RNGKey, DecoderStateT]:
    """Compose a full-path track from a pure per-beat `TrackGenerator`.

    This is the *only* place that loops over a path for a track and the
    *only* place decoder state and key are threaded from one beat to the
    next -- there is no other mutable state anywhere in the pipeline.
    """
    events: list[NoteEvent] = []
    decoder_state = initial_decoder_state
    for state, window in zip(states, windows):
        step = generator(
            state,
            window,
            decoder_state=decoder_state,
            key=key,
            decode_config=decode_config,
            vocabularies=vocabularies,
            edo=edo,
            ticks_per_beat=ticks_per_beat,
        )
        events.extend(step.events)
        decoder_state = step.decoder_state
        key = step.key
    return tuple(events), key, decoder_state


def _require_non_empty_path(path: Sequence[BeatState]) -> Tuple[BeatState, ...]:
    items = tuple(path)
    if not items:
        raise ValueError("path must not be empty.")
    if any(not isinstance(state, BeatState) for state in items):
        raise TypeError("path must contain only BeatState instances.")
    return items


def _decode_states(
    path: Sequence[BeatState],
    *,
    include_terminal_state: bool,
) -> Tuple[BeatState, ...]:
    states = _require_non_empty_path(path)
    if include_terminal_state or len(states) == 1:
        return states
    return states[:-1]


def _groove_token(state: BeatState, vocabularies: Vocabularies) -> GrooveToken:
    return vocabularies.grooves.token_for_id(state.groove_id)


def _chord_token(state: BeatState, vocabularies: Vocabularies) -> ChordToken:
    return vocabularies.chords.token_for_id(state.chord_id)


def _role_label(state: BeatState, vocabularies: Vocabularies) -> str:
    return vocabularies.roles.token_for_id(state.role_id).label


def _head_label(state: BeatState, vocabularies: Vocabularies) -> str:
    return vocabularies.heads.token_for_id(state.head_id).label


def _meter_beats(state: BeatState, vocabularies: Vocabularies) -> int:
    return vocabularies.meters.token_for_id(state.meter_id).beats_per_bar


def _strong_beats(state: BeatState, vocabularies: Vocabularies) -> Tuple[int, ...]:
    return vocabularies.meters.token_for_id(state.meter_id).strong_beats


def _tension_level(state: BeatState, vocabularies: Vocabularies) -> float:
    role = _role_label(state, vocabularies)
    tension = 0.2 + (0.18 * state.boundary_lvl)
    if role == "prep":
        tension += 0.15
    elif role == "change":
        tension += 0.2
    elif role == "cad":
        tension += 0.28
    return min(1.0, tension)


def _musical_tension(state: BeatState, window: BeatWindow,
                     vocabularies: Vocabularies, *, track: Optional[str] = None) -> float:
    """Blend realized BeatState tension with a track-specific section arc."""
    realized = _tension_level(state, vocabularies)
    target = (dict(window.track_tensions).get(track)
              if track is not None else None)
    if target is None:
        target = window.target_tension
    if target is None:
        return realized
    return min(1.0, max(0.0, 0.5 * realized + 0.5 * target))


def _unit_to_velocity(tension: float, decode_config: DecodeConfig) -> float:
    low, high = decode_config.tension_velocity_range
    return low + ((high - low) * tension)


def _unit_to_expression(tension: float, decode_config: DecodeConfig) -> float:
    low, high = decode_config.tension_expression_range
    return low + ((high - low) * tension)


def _should_emit(
    track_density: float, activation_unit: float, tension: float, *, strong: bool
) -> bool:
    if track_density <= 0.0:
        return False
    # Treat the user density as a peak-section target. Track-specific section
    # tension then thins quiet sections and fills high-tension sections.
    dynamic_density = track_density * (0.45 + 0.65 * tension)
    activation = dynamic_density + (0.2 if strong else 0.0)
    return activation_unit < min(1.0, activation)


def build_subbeat_grid(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> Tuple[Tuple[int, ...], ...]:
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    if ticks_per_beat % resolved_decode.subbeats_per_beat != 0:
        raise ValueError("ticks_per_beat must be divisible by subbeats_per_beat.")
    step = ticks_per_beat // resolved_decode.subbeats_per_beat
    grids = []
    for beat_index, _ in enumerate(states):
        start = beat_index * ticks_per_beat
        grids.append(
            tuple(
                start + (step * offset)
                for offset in range(resolved_decode.subbeats_per_beat)
            )
        )
    return tuple(grids)


def _family_offsets(groove: GrooveToken, subbeats_per_beat: int) -> Tuple[int, ...]:
    if groove.family == "straight":
        return (0, 2) if subbeats_per_beat >= 4 else (0,)
    if groove.family == "syncopated":
        return (0, 3) if subbeats_per_beat >= 4 else (0,)
    if groove.family == "swing":
        return (0, 2) if subbeats_per_beat >= 3 else (0,)
    return (0,)


def _fit_pitch_to_register(pitch_pc: int, register: tuple[int, int], edo: int) -> int:
    if not isinstance(edo, int) or isinstance(edo, bool) or edo < 1:
        raise ValueError("edo must be a positive integer.")
    low, high = register
    normalized_pc = pitch_pc % edo
    candidates = tuple(
        pitch for pitch in range(low, high + 1) if pitch % edo == normalized_pc
    )
    if not candidates:
        raise ValueError(
            f"register {register} contains no pitch with class {normalized_pc} "
            f"in {edo}-EDO."
        )
    return candidates[0]


def _nearest_pitch(
    prev_pitch: Optional[int],
    pitch_classes: Iterable[int],
    register: tuple[int, int],
    edo: int,
) -> int:
    pcs = tuple(pitch_classes)
    candidates = [pitch for pitch in range(register[0], register[1] + 1)
                  if pitch % edo in pcs]
    if not candidates:
        return _fit_pitch_to_register(pcs[0], register, edo)
    if prev_pitch is None:
        return min(candidates)
    return min(candidates, key=lambda pitch: (abs(pitch - prev_pitch), pitch))


def _head_pitch_class(state: BeatState, vocabularies: Vocabularies, edo: int) -> int:
    chord = _chord_token(state, vocabularies)
    major_seventh = round(11 * edo / 12)
    minor_seventh = round(10 * edo / 12)
    diminished_seventh = round(9 * edo / 12)
    seventh_interval = {
        "maj": major_seventh,
        "maj7": major_seventh,
        "maj9": major_seventh,
        "6": major_seventh,
        "69": major_seventh,
        "dim": diminished_seventh,
        "dim7": diminished_seventh,
    }.get(chord.quality, minor_seventh)
    intervals = {
        "root": 0,
        "third": round(4 * edo / 12)
        if chord.quality != "min" and chord.quality != "dim"
        else round(3 * edo / 12),
        "fifth": get_fifth_steps(edo),
        "seventh": seventh_interval,
        "upper_approach": 1,
        "lower_approach": -1,
        "extension": round(2 * edo / 12),
        "rest": 0,
    }
    head = _head_label(state, vocabularies)
    interval = intervals.get(head, 0)
    return pc(chord.root_pc + interval, edo)


def _clamp_leap(
    prev_pitch: Optional[int],
    next_pitch: int,
    max_leap: int,
    *,
    edo: int,
    register: tuple[int, int],
    fallback_pitch_classes: Iterable[int] = (),
) -> int:
    if prev_pitch is None:
        return next_pitch
    if abs(next_pitch - prev_pitch) <= max_leap:
        return next_pitch
    pitch_class = next_pitch % edo
    compatible = tuple(
        pitch
        for pitch in range(register[0], register[1] + 1)
        if pitch % edo == pitch_class and abs(pitch - prev_pitch) <= max_leap
    )
    if compatible:
        return min(compatible, key=lambda pitch: (abs(pitch - prev_pitch), pitch))
    # If the requested head cannot fit, prefer a nearby chord tone. Repeating
    # the previous note is the last resort; never jump outside the configured cap.
    fallback_pcs = tuple(fallback_pitch_classes)
    alternatives = tuple(
        pitch for pitch in range(register[0], register[1] + 1)
        if pitch % edo in fallback_pcs and abs(pitch - prev_pitch) <= max_leap
    )
    if alternatives:
        return min(alternatives, key=lambda pitch: (abs(pitch - prev_pitch), abs(pitch - next_pitch), pitch))
    return prev_pitch


def _append_event(
    events: list[NoteEvent],
    *,
    ton: int,
    duration: int,
    pitch: int,
    velocity: float,
    expression: float,
    track: str,
) -> None:
    events.append(
        NoteEvent(
            ton=ton,
            toff=ton + duration,
            h=pitch,
            v=velocity,
            e=(expression,),
            track=track,
        )
    )


def _cleanup_events(events: Sequence[NoteEvent]) -> Tuple[NoteEvent, ...]:
    by_track = sorted(
        events, key=lambda event: (event.track, event.h, event.ton, event.toff)
    )
    cleaned: list[NoteEvent] = []
    last_by_voice: dict[tuple[str, int], NoteEvent] = {}
    for event in by_track:
        key = (event.track, event.h)
        previous = last_by_voice.get(key)
        if previous is not None and event.ton < previous.toff:
            if event.ton <= previous.ton:
                continue
            cleaned[-1] = NoteEvent(
                ton=previous.ton,
                toff=event.ton,
                h=previous.h,
                v=previous.v,
                e=previous.e,
                track=previous.track,
            )
            last_by_voice[key] = cleaned[-1]
        cleaned.append(event)
        last_by_voice[key] = event
    return tuple(
        sorted(cleaned, key=lambda event: (event.ton, event.track, event.h, event.toff))
    )


def gen_bass(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: BassDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[BassDecoderState]:
    """Pure per-beat bass generator (REQ-11)."""
    activation_unit, key = _activation_unit(key, decode_config, window)
    tension = _musical_tension(state, window, vocabularies, track="bass")
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    if decode_config.bass_density <= 0.0:
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)
    chord_changed = (
        window.prev_state is not None
        and window.prev_state.chord_id != state.chord_id
    )
    bass_anchor = (
        state.beat_in_bar == 0 or state.boundary_lvl > 0 or chord_changed
    )
    if not bass_anchor and not _should_emit(
        decode_config.bass_density, activation_unit, tension, strong=strong
    ):
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)

    chord = _chord_token(state, vocabularies)
    role = _role_label(state, vocabularies)
    pitch_pc = chord.root_pc if role != "prep" else pc(chord.root_pc - 1, edo)
    prev_pitch = decoder_state.prev_pitch
    pitch = _nearest_pitch(
        prev_pitch,
        (pitch_pc, pc(chord.root_pc + get_fifth_steps(edo), edo)),
        decode_config.bass_register,
        edo,
    )
    if state.boundary_lvl > 0:
        pitch = _fit_pitch_to_register(chord.root_pc, decode_config.bass_register, edo)
    ton = window.beat_index * ticks_per_beat
    duration = ticks_per_beat if role != "change" else ticks_per_beat // 2
    events: list[NoteEvent] = []
    _append_event(
        events,
        ton=ton,
        duration=duration,
        pitch=pitch,
        velocity=_unit_to_velocity(tension, decode_config),
        expression=_unit_to_expression(tension, decode_config),
        track="bass",
    )
    return TrackStepResult(
        events=tuple(events),
        decoder_state=BassDecoderState(prev_pitch=pitch),
        key=key,
    )


def generate_bass_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
    sections: Optional[Sequence[object]] = None,
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path bass track, composed from `gen_bass` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states, sections=sections)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=BassDecoderState(),
        generator=gen_bass,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=edo,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def gen_comping(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: CompingDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[CompingDecoderState]:
    """Pure per-beat comping generator (REQ-11)."""
    activation_unit, key = _activation_unit(key, decode_config, window)
    tension = _musical_tension(state, window, vocabularies, track="comping")
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    if not _should_emit(decode_config.comping_density, activation_unit, tension, strong=strong):
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)

    groove = _groove_token(state, vocabularies)
    offsets = _family_offsets(groove, decode_config.subbeats_per_beat)
    chord = _chord_token(state, vocabularies)
    pitch_classes = tuple(sorted(chord_pitch_classes(chord.root_pc, chord.quality, edo)))
    voice_count = max(
        decode_config.min_comping_voices,
        min(decode_config.max_comping_voices, len(pitch_classes)),
    )
    if state.boundary_lvl > 0:
        voice_count = decode_config.max_comping_voices

    previous_voicing = decoder_state.previous_voicing
    voices: list[int] = []
    for voice_idx in range(voice_count):
        target_pc = pitch_classes[voice_idx % len(pitch_classes)]
        prev_pitch = (
            None
            if voice_idx >= len(previous_voicing)
            else previous_voicing[voice_idx]
        )
        voices.append(
            _nearest_pitch(prev_pitch, (target_pc,), decode_config.comping_register, edo)
        )
    next_voicing = tuple(sorted(voices))

    events: list[NoteEvent] = []
    dynamic_density = decode_config.comping_density * (0.45 + 0.65 * tension)
    for offset in offsets[: max(1, round(dynamic_density * len(offsets)))]:
        ton = (window.beat_index * ticks_per_beat) + (
            (ticks_per_beat // decode_config.subbeats_per_beat) * offset
        )
        for pitch in next_voicing:
            _append_event(
                events,
                ton=ton,
                duration=ticks_per_beat // 2,
                pitch=pitch,
                velocity=_unit_to_velocity(tension, decode_config),
                expression=_unit_to_expression(tension, decode_config),
                track="comping",
            )
    return TrackStepResult(
        events=tuple(events),
        decoder_state=CompingDecoderState(previous_voicing=next_voicing),
        key=key,
    )


def generate_comping_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
    sections: Optional[Sequence[object]] = None,
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path comping track, composed from `gen_comping` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states, sections=sections)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=CompingDecoderState(),
        generator=gen_comping,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=edo,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def gen_lead(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: LeadDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[LeadDecoderState]:
    """Pure per-beat lead generator (REQ-11)."""
    activation_unit, key = _activation_unit(key, decode_config, window)
    tension = _musical_tension(state, window, vocabularies, track="lead")
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    if not _should_emit(decode_config.lead_density, activation_unit, tension, strong=strong):
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)
    head = _head_label(state, vocabularies)
    if head == "rest" and state.boundary_lvl == 0:
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)

    prev_pitch = decoder_state.prev_pitch
    head_pc = _head_pitch_class(state, vocabularies, edo)
    if window.scale_pitch_classes:
        allowed = tuple(value % edo for value in window.scale_pitch_classes)
        head_pc = min(allowed, key=lambda value: min((value - head_pc) % edo,
                                                     (head_pc - value) % edo))
    # Start near the register center so descending motion has room as well.
    anchor = prev_pitch if prev_pitch is not None else sum(decode_config.lead_register) // 2
    pitch = _nearest_pitch(anchor, (head_pc,), decode_config.lead_register, edo)
    chord = _chord_token(state, vocabularies)
    pitch = _clamp_leap(
        prev_pitch,
        pitch,
        decode_config.max_lead_leap_steps,
        edo=edo,
        register=decode_config.lead_register,
        fallback_pitch_classes=chord_pitch_classes(chord.root_pc, chord.quality, edo),
    )
    ton = window.beat_index * ticks_per_beat
    duration = ticks_per_beat if state.boundary_lvl > 0 else ticks_per_beat // 2
    events: list[NoteEvent] = []
    _append_event(
        events,
        ton=ton,
        duration=duration,
        pitch=pitch,
        velocity=_unit_to_velocity(tension, decode_config),
        expression=_unit_to_expression(tension, decode_config),
        track="lead",
    )
    return TrackStepResult(
        events=tuple(events), decoder_state=LeadDecoderState(prev_pitch=pitch), key=key
    )


def generate_lead_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
    generator: Optional[TrackGenerator[LeadDecoderState]] = None,
    sections: Optional[Sequence[object]] = None,
    scale_pitch_classes: Sequence[int] = (),
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path lead track, composed from `gen_lead` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states, sections=sections,
                             scale_pitch_classes=scale_pitch_classes)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=LeadDecoderState(),
        generator=gen_lead if generator is None else generator,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=edo,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def gen_drums(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: DrumDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[DrumDecoderState]:
    """Pure per-beat drum generator (REQ-11). `edo` is accepted (unused) only
    to satisfy the shared `TrackGenerator` call signature -- drum pitches are
    fixed MIDI numbers, not EDO-relative."""
    del edo
    activation_unit, key = _activation_unit(key, decode_config, window)
    tension = _musical_tension(state, window, vocabularies, track="drums")
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    if decode_config.drum_density <= 0.0:
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)
    should_emit = _should_emit(
        decode_config.drum_density, activation_unit, tension, strong=strong
    )
    step_ticks = ticks_per_beat // decode_config.subbeats_per_beat
    groove = _groove_token(state, vocabularies)
    offsets = _family_offsets(groove, decode_config.subbeats_per_beat)
    dynamic_density = decode_config.drum_density * (0.45 + 0.65 * tension)
    events: list[NoteEvent] = []
    beat_start = window.beat_index * ticks_per_beat

    # A light closed-hat pulse is the rhythmic floor. Kick and snare anchors
    # follow the meter, while density and the activation draw control extra
    # groove-family hits. Density zero remains a hard mute above.
    _append_event(
        events,
        ton=beat_start,
        duration=max(step_ticks // 2, 1),
        pitch=DRUM_PITCHES["hat_closed"],
        velocity=0.22 + (0.22 * tension),
        expression=_unit_to_expression(tension, decode_config),
        track="drums",
    )
    if state.beat_in_bar == 0 or (strong and state.beat_in_bar != 0):
        anchor_pitch = DRUM_PITCHES["kick"]
    else:
        meter = vocabularies.meters.token_for_id(state.meter_id)
        weak_beats = tuple(
            beat for beat in range(meter.beats_per_bar)
            if beat not in meter.strong_beats
        )
        if meter.beats_per_bar == 4:
            backbeats = (1, 3)
        elif meter.beats_per_bar == 3:
            backbeats = (2,)
        elif meter.beats_per_bar == 5:
            backbeats = (2, 4)
        elif meter.beats_per_bar == 7:
            backbeats = (2, 4, 6)
        else:
            backbeats = weak_beats[-1:]
        anchor_pitch = DRUM_PITCHES["snare"] if state.beat_in_bar in backbeats else None
    if anchor_pitch is not None:
        _append_event(
            events,
            ton=beat_start,
            duration=max(step_ticks // 2, 1),
            pitch=anchor_pitch,
            velocity=(0.34 + 0.48 * tension),
            expression=_unit_to_expression(tension, decode_config),
            track="drums",
        )

    if should_emit and len(offsets) > 1 and activation_unit < dynamic_density:
        offset = offsets[1]
        pitch = (DRUM_PITCHES["snare"]
                 if state.beat_in_bar % 2 else DRUM_PITCHES["hat_closed"])
        ton = beat_start + (offset * step_ticks)
        _append_event(
            events,
            ton=ton,
            duration=max(step_ticks // 2, 1),
            pitch=pitch,
            velocity=0.28 + (0.42 * tension),
            expression=_unit_to_expression(tension, decode_config),
            track="drums",
        )
    return TrackStepResult(
        events=tuple(events),
        decoder_state=DrumDecoderState(),
        key=key,
    )


def generate_drum_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
    generator: Optional[TrackGenerator[DrumDecoderState]] = None,
    sections: Optional[Sequence[object]] = None,
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path drum track, composed from `gen_drums` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states, sections=sections)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=DrumDecoderState(),
        generator=gen_drums if generator is None else generator,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=12,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def decode_path_to_score(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    tempo_bpm: float = 120.0,
    include_terminal_state: bool = False,
    lead_generator: Optional[TrackGenerator[LeadDecoderState]] = None,
    drum_generator: Optional[TrackGenerator[DrumDecoderState]] = None,
    sections: Optional[Sequence[object]] = None,
    scale_pitch_classes: Sequence[int] = (),
    instrument_layers: Sequence[object] = (),
    composer: str = "legacy",
    composer_config: Optional[Any] = None,
    composer_diagnostics: Optional[dict[str, Any]] = None,
) -> tuple[Score, RNGKey]:
    """Decode a BeatState path into a multi-track symbolic score."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)

    if composer == "layered":
        from aimusic.compose import compose_score
        from aimusic.compose.types import ComposerConfig
        c_cfg = composer_config if isinstance(composer_config, ComposerConfig) else ComposerConfig()
        score, diag = compose_score(
            states,
            key=key,
            vocabularies=vocabularies,
            sections=sections,
            cfg=c_cfg,
            edo=edo,
            ticks_per_beat=ticks_per_beat,
            tempo_bpm=tempo_bpm,
        )
        if composer_diagnostics is not None and isinstance(composer_diagnostics, dict):
            composer_diagnostics.update(diag)
        return score, key.next_key()
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    track_keys, next_key = allocate_named_keys(
        key, ("decoder.comping", "decoder.bass", "decoder.lead", "decoder.drums")
    )
    comping, _ = generate_comping_events(
                states,
                key=track_keys["decoder.comping"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
                sections=sections,
            )
    bass, _ = generate_bass_events(
                states,
                key=track_keys["decoder.bass"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
                sections=sections,
            )
    lead, _ = generate_lead_events(
                states,
                key=track_keys["decoder.lead"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
                generator=lead_generator,
                sections=sections,
                scale_pitch_classes=scale_pitch_classes,
            )
    drums, _ = generate_drum_events(
                states,
                key=track_keys["decoder.drums"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
                generator=drum_generator,
                sections=sections,
            )
    events = list(comping) + list(bass) + list(lead) + list(drums)
    if instrument_layers:
        windows = _build_windows(states, sections=sections)
        for layer in instrument_layers:
            active = False
            layer_sections = set(layer.sections)
            for index, (state, window) in enumerate(zip(states, windows)):
                if window.section_name not in layer_sections:
                    active = False
                    continue
                tension = _musical_tension(
                    state, window, vocabularies, track=layer.track_name
                )
                was_active = active
                active = tension >= (layer.threshold_off if active else layer.threshold_on)
                if not active:
                    continue
                chord = _chord_token(state, vocabularies)
                chord_pcs = chord_pitch_classes(chord.root_pc, chord.quality, edo)
                pcs = tuple(pc_value for pc_value in chord_pcs
                            if not scale_pitch_classes or pc_value % edo in scale_pitch_classes)
                if not pcs:
                    pcs = chord_pcs
                # Let the pad hold until the next harmonic or section boundary.
                # Brass answers on metrical accents, with a wider voicing only
                # at major phrase boundaries.
                strong = state.beat_in_bar in _strong_beats(state, vocabularies)
                phrase_accent = strong or state.boundary_lvl >= 2
                if layer.role == "accent" and not phrase_accent:
                    continue
                if layer.role == "sustain" and index > 0:
                    previous_window = windows[index - 1]
                    previous_state = states[index - 1]
                    if (was_active and previous_window.section_name == window.section_name
                            and previous_state.chord_id == state.chord_id
                            and active):
                        continue
                base = 60 if layer.role == "sustain" else 67
                if layer.role == "sustain":
                    end_index = index + 1
                    max_hold = max(1, _meter_beats(state, vocabularies))
                    while end_index < len(states) and end_index - index < max_hold:
                        if (windows[end_index].section_name != window.section_name
                                or states[end_index].chord_id != state.chord_id):
                            break
                        end_index += 1
                    duration = max(1, end_index - index) * ticks_per_beat
                    layer_pitches = pcs[:3]
                    velocity = min(0.86, 0.22 + 0.54 * tension)
                else:
                    duration = max(1, ticks_per_beat // 2)
                    layer_pitches = pcs[:2] if state.boundary_lvl >= 2 else pcs[:1]
                    velocity = min(0.84, 0.24 + 0.48 * tension)
                for pitch_class in layer_pitches:
                    pitch = min(96, max(48, base + round(int(pitch_class) * 12 / edo)))
                    events.append(NoteEvent(
                        ton=window.beat_index * ticks_per_beat,
                        toff=window.beat_index * ticks_per_beat + duration,
                        h=pitch, v=velocity,
                        track=layer.track_name,
                    ))
    _logger.info(f"Decoded {len(events)} note events ({len(states)} beats)")
    return Score(
        note_events=_cleanup_events(events),
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=tempo_bpm,
    ), next_key
