"""aimusic.arrangement — Sub-beat grid, rhythm patterns, role splitting, and layering.

Implements arrangement features as pure functions, called from one place in the pipeline.
All features default to off, producing byte-identical output to before.
"""
from __future__ import annotations

from typing import Optional, Sequence

from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey, choice
from aimusic.core.vocab import Vocabularies
from aimusic.decode import (
    DEFAULT_TICKS_PER_BEAT,
    DRUM_PITCHES,
    _cleanup_events,
    _fit_pitch_to_register,
    _head_pitch_class,
)
from aimusic.scoring.tension import beat_tension
from aimusic.theory.tonal import chord_pitch_classes

PERCUSSION_TABLE: dict[bool, tuple[int, ...]] = {
    True: (DRUM_PITCHES["kick"], DRUM_PITCHES["hat_closed"]),
    False: (DRUM_PITCHES["snare"], DRUM_PITCHES["hat_closed"]),
}

# Mapping of section label to the set of active roles.
DEFAULT_SECTION_LAYERING: dict[str, set[str]] = {
    # 3 equal parts (start, middle, end)
    "start": {"harmony"},
    "middle": {"harmony", "bass"},
    "end": {"bass", "harmony", "melody", "perc"},
    # Common formal sections
    "intro": {"harmony"},
    "verse": {"harmony", "bass"},
    "theme": {"harmony", "bass"},
    "bridge": {"melody", "harmony"},
    "climax": {"bass", "harmony", "melody", "perc"},
    "return": {"bass", "harmony", "melody", "perc"},
    "outro": {"harmony", "bass"},
}


def get_section_for_beat(
    beat_index: int,
    total_beats: int,
    sections: Optional[Sequence[object]] = None,
) -> str:
    """Determine the section label for a given beat index."""
    if sections:
        named_sections = [
            s
            for s in sections
            if getattr(s, "name", "") not in ("", "method_a_single_pass")
        ]
        if named_sections:
            for s in named_sections:
                start = getattr(s, "start_time", 0)
                end = getattr(s, "end_time", total_beats)
                if start <= beat_index < end:
                    return str(getattr(s, "name", "")).lower()
            last_name = getattr(named_sections[-1], "name", "end")
            return str(last_name).lower()

    # Fallback: split piece into 3 equal parts (start, middle, end)
    p1 = total_beats // 3
    p2 = 2 * total_beats // 3
    if beat_index < p1:
        return "start"
    elif beat_index < p2:
        return "middle"
    else:
        return "end"


def get_active_roles(
    section_label: str,
    layering_table: Optional[dict[str, set[str]]] = None,
) -> set[str]:
    """Return the set of active roles for a given section label."""
    table = DEFAULT_SECTION_LAYERING if layering_table is None else layering_table
    return table.get(section_label.lower(), {"bass", "harmony", "melody", "perc"})


def apply_layering_to_score(
    score: Score,
    total_beats: int,
    *,
    layering: str = "off",
    sections: Optional[Sequence[object]] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> Score:
    """Filter score note events by active roles per section when layering == 'auto'."""
    if layering != "auto":
        return score

    track_to_role = {
        "bass": "bass",
        "comping": "harmony",
        "harmony": "harmony",
        "lead": "melody",
        "melody": "melody",
        "drums": "perc",
        "perc": "perc",
        "percussion": "perc",
    }

    filtered_events: list[NoteEvent] = []
    for ev in score.note_events:
        b_idx = ev.ton // ticks_per_beat
        sec_label = get_section_for_beat(b_idx, total_beats, sections=sections)
        active_roles = get_active_roles(sec_label)
        role = track_to_role.get(ev.track.lower(), ev.track.lower())
        if role in active_roles:
            filtered_events.append(ev)

    return Score(
        note_events=tuple(filtered_events),
        ticks_per_beat=score.ticks_per_beat,
        tempo_bpm=score.tempo_bpm,
    )

# Small table of rhythm patterns per subdivision: [1, 0, ...] on/off values.
RHYTHM_PATTERNS: dict[int, dict[str, list[list[int]]]] = {
    1: {
        "off": [[1]],
        "low": [[1]],
        "high": [[1]],
    },
    2: {
        "off": [[1, 1]],
        "low": [
            [1, 1],
            [1, 0],
        ],
        "high": [
            [1, 1],
            [1, 0],
            [0, 1],
        ],
    },
    4: {
        "off": [[1, 1, 1, 1]],
        "low": [
            [1, 1, 1, 1],
            [1, 0, 1, 0],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
        ],
        "high": [
            [1, 1, 1, 1],
            [1, 0, 1, 0],
            [1, 0, 1, 1],
            [1, 1, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 0, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
        ],
    },
}


def get_node_tension(
    node: BeatState,
    vocabularies: Optional[Vocabularies] = None,
    edo: int = 12,
    prev_node: Optional[BeatState] = None,
) -> float:
    """Compute tension value in [0, 1] for a node."""
    if vocabularies is None:
        base = 0.2 + (0.18 * node.boundary_lvl)
        return min(1.0, base)
    return beat_tension(prev_node, node, vocabularies, edo)


def pick_rhythm_pattern(
    subdivision: int,
    variety: str = "off",
    *,
    tension: Optional[float] = None,
    key: Optional[RNGKey] = None,
    beat_index: int = 0,
) -> list[int]:
    """Pick a rhythm pattern from the library, optionally scaled by tension."""
    if variety not in ("off", "low", "high"):
        raise ValueError(f"rhythm_variety must be 'off', 'low', or 'high'; got {variety}")
    if subdivision not in (1, 2, 4):
        raise ValueError(f"subdivision must be 1, 2, or 4; got {subdivision}")

    patterns = RHYTHM_PATTERNS[subdivision].get(variety, [[1] * subdivision])
    if variety == "off" and tension is None:
        return patterns[0]

    # If tension is specified, scale density with tension:
    # Low tension uses sparse patterns; high tension uses dense patterns
    if tension is not None:
        sorted_patterns = sorted(
            RHYTHM_PATTERNS[subdivision]["high"],
            key=lambda p: (sum(p), p),
        )
        t_clamped = max(0.0, min(1.0, float(tension)))
        idx = min(int(t_clamped * len(sorted_patterns)), len(sorted_patterns) - 1)
        return sorted_patterns[idx]

    if key is None or len(patterns) == 1:
        return patterns[0]

    beat_key = key.derive(f"rhythm.beat_{beat_index}")
    pattern, _ = choice(beat_key, patterns)
    return pattern


def get_subbeat_slots(
    beat: BeatState,
    subdivision: int = 1,
    *,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    beat_index: int = 0,
) -> tuple[int, ...]:
    """Take one beat (node) and return N sub-slots (2 for 8ths, 4 for 16ths).

    Flag: --subdivision 1|2|4, where 1 is today's behavior.
    Returns absolute tick onset positions for the sub-slots within the given beat.
    """
    del beat  # Available for future node-dependent timing (swing/groove)
    if subdivision not in (1, 2, 4):
        raise ValueError(f"subdivision must be 1, 2, or 4; got {subdivision}")
    step = ticks_per_beat // subdivision
    start = beat_index * ticks_per_beat
    return tuple(start + (offset * step) for offset in range(subdivision))


def apply_subdivision(
    score: Score,
    path: Sequence[BeatState],
    *,
    subdivision: int = 1,
    rhythm_variety: str = "off",
    density_by_tension: bool = False,
    vocabularies: Optional[Vocabularies] = None,
    edo: int = 12,
    key: Optional[RNGKey] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> Score:
    """Apply sub-beat grid subdivision and rhythm patterns inside each beat.

    When subdivision == 1 and rhythm_variety == "off" and not density_by_tension,
    returns the score unchanged.
    """
    if subdivision == 1 and rhythm_variety == "off" and not density_by_tension:
        return score

    if subdivision not in (1, 2, 4):
        raise ValueError(f"subdivision must be 1, 2, or 4; got {subdivision}")

    slot_ticks = ticks_per_beat // subdivision

    # Group original score notes by beat index
    events_by_beat: dict[int, list[NoteEvent]] = {}
    for ev in score.note_events:
        b_idx = ev.ton // ticks_per_beat
        events_by_beat.setdefault(b_idx, []).append(ev)

    new_events: list[NoteEvent] = []
    total_beats = len(path)
    for b_idx in range(total_beats):
        node = path[b_idx]
        slots = get_subbeat_slots(
            node,
            subdivision=subdivision,
            ticks_per_beat=ticks_per_beat,
            beat_index=b_idx,
        )
        orig_events = events_by_beat.get(b_idx, [])
        if not orig_events:
            continue

        beat_tension_val = None
        if density_by_tension:
            prev_node = path[b_idx - 1] if b_idx > 0 else None
            beat_tension_val = get_node_tension(
                node,
                vocabularies=vocabularies,
                edo=edo,
                prev_node=prev_node,
            )

        pattern = pick_rhythm_pattern(
            subdivision,
            variety=rhythm_variety,
            tension=beat_tension_val,
            key=key,
            beat_index=b_idx,
        )

        # Extract unique note expressions per track and pitch for this beat
        unique_notes: dict[tuple[str, int], NoteEvent] = {}
        for ev in orig_events:
            note_key = (ev.track, ev.h)
            if note_key not in unique_notes:
                unique_notes[note_key] = ev

        for s_idx, slot_onset in enumerate(slots):
            if s_idx < len(pattern) and not pattern[s_idx]:
                continue
            for ev in unique_notes.values():
                dur = min(ev.toff - ev.ton, slot_ticks)
                if dur <= 0:
                    dur = slot_ticks
                new_events.append(
                    NoteEvent(
                        ton=slot_onset,
                        toff=slot_onset + dur,
                        h=ev.h,
                        v=ev.v,
                        e=ev.e,
                        track=ev.track,
                    )
                )

    return Score(
        note_events=_cleanup_events(new_events),
        ticks_per_beat=score.ticks_per_beat,
        tempo_bpm=score.tempo_bpm,
    )


def split_node_into_roles(
    node: BeatState,
    vocabularies: Vocabularies,
    edo: int = 12,
    *,
    beat_index: int = 0,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> dict[str, list[NoteEvent]]:
    """Turn each node into per-role note lists: bass, harmony, melody, perc.

    - bass: plays the chord root on strong beats.
    - harmony: plays the chord tones as sustained notes.
    - melody: plays the existing line (melodic head).
    - perc: plays a fixed pattern from a small table.
    All roles read the same beat index, sharing the exact same clock.
    """
    roles_notes: dict[str, list[NoteEvent]] = {
        "bass": [],
        "harmony": [],
        "melody": [],
        "perc": [],
    }

    ton = beat_index * ticks_per_beat
    toff = ton + ticks_per_beat

    meter = vocabularies.meters.token_for_id(node.meter_id)
    is_strong = node.beat_in_bar in meter.strong_beats
    chord = vocabularies.chords.token_for_id(node.chord_id)

    # 1. Bass: plays chord root on strong beats
    if is_strong:
        bass_pitch = _fit_pitch_to_register(chord.root_pc, (28, 52), edo)
        roles_notes["bass"].append(
            NoteEvent(
                ton=ton,
                toff=toff,
                h=bass_pitch,
                v=0.7,
                e=(0.5,),
                track="bass",
            )
        )

    # 2. Harmony: plays chord tones as sustained notes
    chord_pcs = sorted(chord_pitch_classes(chord.root_pc, chord.quality, edo))
    for pc in chord_pcs:
        h_pitch = _fit_pitch_to_register(pc, (48, 72), edo)
        roles_notes["harmony"].append(
            NoteEvent(
                ton=ton,
                toff=toff,
                h=h_pitch,
                v=0.55,
                e=(0.5,),
                track="harmony",
            )
        )

    # 3. Melody: plays existing line (melodic head)
    head_pc = _head_pitch_class(node, vocabularies, edo)
    melody_pitch = _fit_pitch_to_register(head_pc, (60, 88), edo)
    roles_notes["melody"].append(
        NoteEvent(
            ton=ton,
            toff=toff,
            h=melody_pitch,
            v=0.75,
            e=(0.5,),
            track="melody",
        )
    )

    # 4. Percussion: fixed pattern from small table
    drum_pitches = PERCUSSION_TABLE[is_strong]
    dur = max(ticks_per_beat // 2, 1)
    for d_pitch in drum_pitches:
        roles_notes["perc"].append(
            NoteEvent(
                ton=ton,
                toff=ton + dur,
                h=d_pitch,
                v=0.8,
                e=(0.5,),
                track="perc",
            )
        )

    roles_notes["percussion"] = roles_notes["perc"]
    return roles_notes


def build_role_split_score(
    path: Sequence[BeatState],
    vocabularies: Vocabularies,
    edo: int = 12,
    *,
    roles: Sequence[str] = ("bass", "harmony", "melody", "perc"),
    layering: str = "off",
    sections: Optional[Sequence[object]] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    tempo_bpm: float = 120.0,
) -> Score:
    """Build a score by turning each node in path into the requested per-role note lists."""
    normalized_roles = []
    for r in roles:
        r_clean = r.strip().lower()
        if r_clean == "percussion":
            r_clean = "perc"
        normalized_roles.append(r_clean)

    events: list[NoteEvent] = []
    total_beats = len(path)
    for b_idx, node in enumerate(path):
        active_roles = set(normalized_roles)
        if layering == "auto":
            sec_label = get_section_for_beat(b_idx, total_beats, sections=sections)
            active_roles = active_roles.intersection(get_active_roles(sec_label))

        role_dict = split_node_into_roles(
            node,
            vocabularies,
            edo,
            beat_index=b_idx,
            ticks_per_beat=ticks_per_beat,
        )
        for role_name in normalized_roles:
            if role_name in active_roles and role_name in role_dict:
                events.extend(role_dict[role_name])

    return Score(
        note_events=_cleanup_events(events),
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=tempo_bpm,
    )


def apply_arrangement(
    score: Score,
    path: Sequence[BeatState],
    *,
    vocabularies: Optional[Vocabularies] = None,
    edo: int = 12,
    subdivision: int = 1,
    rhythm_variety: str = "off",
    roles: Optional[str | Sequence[str]] = None,
    layering: str = "off",
    density_by_tension: bool = False,
    sections: Optional[Sequence[object]] = None,
    key: Optional[RNGKey] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> Score:
    """Single dispatch point for arrangement features.

    When all flags are off / default, returns score unchanged.
    """
    total_beats = len(path)
    if roles is not None and vocabularies is not None:
        if isinstance(roles, str):
            roles_list = [r.strip() for r in roles.split(",") if r.strip()]
        else:
            roles_list = list(roles)
        score = build_role_split_score(
            path,
            vocabularies=vocabularies,
            edo=edo,
            roles=roles_list,
            layering=layering,
            sections=sections,
            ticks_per_beat=ticks_per_beat,
            tempo_bpm=score.tempo_bpm,
        )
    elif layering == "auto":
        score = apply_layering_to_score(
            score,
            total_beats,
            layering=layering,
            sections=sections,
            ticks_per_beat=ticks_per_beat,
        )

    if subdivision != 1 or rhythm_variety != "off" or density_by_tension:
        score = apply_subdivision(
            score,
            path,
            subdivision=subdivision,
            rhythm_variety=rhythm_variety,
            density_by_tension=density_by_tension,
            vocabularies=vocabularies,
            edo=edo,
            key=key,
            ticks_per_beat=ticks_per_beat,
        )
    return score
