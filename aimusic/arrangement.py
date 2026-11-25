"""aimusic.arrangement — Sub-beat grid, rhythm patterns, role splitting, and layering.

Implements arrangement features as pure functions, called from one place in the pipeline.
All features default to off, producing byte-identical output to before.
"""
from __future__ import annotations

from typing import Optional, Sequence

from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey, choice
from aimusic.decode import DEFAULT_TICKS_PER_BEAT, _cleanup_events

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


def pick_rhythm_pattern(
    subdivision: int,
    variety: str = "off",
    *,
    key: Optional[RNGKey] = None,
    beat_index: int = 0,
) -> list[int]:
    """Pick a rhythm pattern for a beat from the pattern library."""
    if variety not in ("off", "low", "high"):
        raise ValueError(f"rhythm_variety must be 'off', 'low', or 'high'; got {variety}")
    if subdivision not in (1, 2, 4):
        raise ValueError(f"subdivision must be 1, 2, or 4; got {subdivision}")

    patterns = RHYTHM_PATTERNS[subdivision].get(variety, [[1] * subdivision])
    if variety == "off" or key is None or len(patterns) == 1:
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
    key: Optional[RNGKey] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> Score:
    """Apply sub-beat grid subdivision and rhythm patterns inside each beat.

    When subdivision == 1 and rhythm_variety == "off" (today's behavior),
    returns the score unchanged.
    When subdivision in (2, 4) or rhythm_variety in ("low", "high"), places notes
    at the sub-slots chosen by the rhythm pattern library.
    """
    if subdivision == 1 and rhythm_variety == "off":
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

        pattern = pick_rhythm_pattern(
            subdivision,
            variety=rhythm_variety,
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


def apply_arrangement(
    score: Score,
    path: Sequence[BeatState],
    *,
    subdivision: int = 1,
    rhythm_variety: str = "off",
    key: Optional[RNGKey] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> Score:
    """Single dispatch point for arrangement features.

    When all flags are off / default, returns score unchanged.
    """
    if subdivision != 1 or rhythm_variety != "off":
        score = apply_subdivision(
            score,
            path,
            subdivision=subdivision,
            rhythm_variety=rhythm_variety,
            key=key,
            ticks_per_beat=ticks_per_beat,
        )
    return score
