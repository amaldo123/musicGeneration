from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

from aimusic.core.rng import RNGKey, random_unit


def op_sequence(intervals: Sequence[int], step: int) -> tuple[int, ...]:
    """Transpose motif intervals by a constant step."""
    return tuple(i + step for i in intervals)


def op_invert(intervals: Sequence[int]) -> tuple[int, ...]:
    """Melodic inversion: flip intervals around the anchor (negate)."""
    return tuple(-i for i in intervals)


def op_retrograde(
    intervals: Sequence[int], rhythm: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Melodic and rhythmic retrograde (reverse)."""
    return tuple(reversed(intervals)), tuple(reversed(rhythm))


def op_augment(rhythm: Sequence[int], factor: float = 2.0) -> tuple[int, ...]:
    """Augment rhythm durations by a factor (default 2x)."""
    return tuple(max(1, int(round(r * factor))) for r in rhythm)


def op_diminish(rhythm: Sequence[int], factor: float = 0.5) -> tuple[int, ...]:
    """Diminish rhythm durations by a factor (default 0.5x)."""
    return tuple(max(1, int(round(r * factor))) for r in rhythm)


def op_fragment(
    intervals: Sequence[int], rhythm: Sequence[int], n: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Extract the first n notes of a motif."""
    n = max(1, min(n, len(intervals)))
    return tuple(intervals[:n]), tuple(rhythm[:n])


def op_ornament(
    intervals: Sequence[int], rhythm: Sequence[int], key: RNGKey
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Ornament a motif by inserting neighbor / passing notes."""
    new_intervals: list[int] = []
    new_rhythm: list[int] = []
    for idx, (inv, dur) in enumerate(zip(intervals, rhythm)):
        new_intervals.append(inv)
        if dur >= 2 and idx < len(intervals) - 1:
            u, key = random_unit(key)
            if u > 0.4:
                # Insert neighbor tone
                step = 1 if u > 0.7 else -1
                new_intervals.append(inv + step)
                half = dur // 2
                new_rhythm.append(half)
                new_rhythm.append(dur - half)
                continue
        new_rhythm.append(dur)
    return tuple(new_intervals), tuple(new_rhythm)


def op_displace(rhythm: Sequence[int], steps: int) -> tuple[int, ...]:
    """Rhythmic displacement (rotation or offset)."""
    if not rhythm:
        return ()
    shift = steps % len(rhythm)
    return tuple(rhythm[shift:] + rhythm[:shift])


@dataclass(frozen=True)
class MotifDefinition:
    name: str
    intervals: tuple[int, ...]  # Scale degree or semitone offsets from root
    rhythm: tuple[int, ...]     # Durations in grid steps (subbeats)
    source_section: str = "theme"


@dataclass(frozen=True)
class MotifOccurrence:
    bar_index: int
    motif_name: str
    operator_name: str  # 'exact' | 'sequence' | 'invert' | 'retrograde' | 'augment' | 'diminish' | 'fragment' | 'ornament'
    operator_param: int = 0


@dataclass(frozen=True)
class MotifPlan:
    """Pre-computed, immutable motif development plan across the entire piece."""
    definitions: Mapping[str, MotifDefinition]
    occurrences: tuple[MotifOccurrence, ...]

    def get_occurrence(self, bar_index: int) -> Optional[MotifOccurrence]:
        for occ in self.occurrences:
            if occ.bar_index == bar_index:
                return occ
        return None


def generate_seed_motif(key: RNGKey, length: int = 5) -> MotifDefinition:
    """Generate an anchor motif from a seeded melodic walk."""
    intervals: list[int] = [0]
    rhythms: list[int] = []
    curr = 0
    k = key
    for _ in range(length - 1):
        u_step, k = random_unit(k)
        step = -2 if u_step < 0.2 else (-1 if u_step < 0.4 else (1 if u_step < 0.7 else 2))
        curr += step
        intervals.append(curr)
        u_rhythm, k = random_unit(k)
        rhythms.append(2 if u_rhythm < 0.6 else 4)
    rhythms.append(4)
    return MotifDefinition(name="primary", intervals=tuple(intervals), rhythm=tuple(rhythms))
