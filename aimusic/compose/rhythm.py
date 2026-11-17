from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from aimusic.core.rng import RNGKey, random_unit, shuffle

PATTERNS_DIR = Path(__file__).parent / "patterns"
_LOADED_PATTERNS: dict[str, dict[str, Any]] = {}


def load_pattern_library(style: str) -> dict[str, Any]:
    """Load cached JSON patterns for a given style (pop, funk, waltz)."""
    if style not in _LOADED_PATTERNS:
        json_path = PATTERNS_DIR / f"{style}.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                _LOADED_PATTERNS[style] = json.load(f)
        else:
            # Fallback to pop if requested style doesn't have a file
            fallback_path = PATTERNS_DIR / "pop.json"
            with open(fallback_path, "r", encoding="utf-8") as f:
                _LOADED_PATTERNS[style] = json.load(f)
    return _LOADED_PATTERNS[style]


def euclid(k: int, n: int, rot: int = 0) -> tuple[int, ...]:
    """Bjorklund Euclidean rhythm generator returning a binary tuple of length n with k onsets."""
    if n <= 0:
        return ()
    k = max(0, min(k, n))
    if k == 0:
        return (0,) * n
    if k == n:
        return (1,) * n

    # Bjorklund algorithm
    groups: list[list[int]] = [[1] for _ in range(k)]
    remainders: list[list[int]] = [[0] for _ in range(n - k)]

    while remainders:
        num_groups = len(groups)
        num_rem = len(remainders)
        min_len = min(num_groups, num_rem)
        for i in range(min_len):
            groups[i].extend(remainders.pop(0))
        if len(remainders) > 0 and len(remainders) < num_groups:
            # Transfer excess groups to remainders
            remainders = groups[min_len:]
            groups = groups[:min_len]

    pattern: list[int] = []
    for g in groups:
        pattern.extend(g)

    if rot != 0:
        rot = rot % n
        pattern = pattern[-rot:] + pattern[:-rot]
    return tuple(pattern)


def metrical_weight(step: int, total_steps: int, beats_per_bar: int, subbeats: int) -> float:
    """Calculate the metric hierarchy weight of a grid step in [0, 1]."""
    if total_steps <= 0:
        return 0.5
    beat_step = step % subbeats
    beat_idx = (step // subbeats) % beats_per_bar

    if beat_idx == 0 and beat_step == 0:
        return 1.0  # Downbeat
    if beat_step == 0:
        # Strong interior beats (e.g. beat 2 in 4/4 or beat 3 in 4/4)
        if beats_per_bar == 4 and beat_idx == 2:
            return 0.85
        return 0.75
    if subbeats >= 4 and beat_step == subbeats // 2:
        return 0.5  # 8th note offbeat
    return 0.25  # 16th note subdivision


def syncopation(pattern: tuple[int, ...], weights: tuple[float, ...]) -> float:
    """Longuet-Higgins & Lee metric syncopation measure.

    Syncopation occurs when an onset on a weak metric step is followed by a
    rest on a stronger metric step.
    """
    n = len(pattern)
    if n == 0 or len(weights) != n:
        return 0.0

    total_sync = 0.0
    for i in range(n):
        if pattern[i] == 1:
            next_idx = (i + 1) % n
            # If the next step has higher metric weight and is a rest
            if pattern[next_idx] == 0 and weights[next_idx] > weights[i]:
                total_sync += (weights[next_idx] - weights[i])
    return total_sync


def step_probs(
    total_steps: int,
    beats_per_bar: int,
    subbeats: int,
    tension: float,
    groove_family: str = "straight",
    role: str = "groove",
) -> tuple[float, ...]:
    """Generate per-step onset probabilities from metric weights, tension, and role."""
    weights = [
        metrical_weight(step, total_steps, beats_per_bar, subbeats)
        for step in range(total_steps)
    ]
    probs: list[float] = []
    for step, w in enumerate(weights):
        # Base probability shaped by role and metric weight
        if role == "pad":
            p = 0.9 if step == 0 else 0.05
        elif role in ("riff", "solo", "counter"):
            p = 0.3 + 0.4 * w + 0.3 * tension
        elif role == "stab":
            p = 0.6 * w if step % (subbeats * 2) == 0 else 0.1
        else:  # groove / pulse / arp
            p = 0.2 + 0.5 * w + 0.3 * tension

        # Groove family micro-adjustments
        if groove_family == "syncopated" and (step % subbeats) in (subbeats - 1, 1):
            p = min(1.0, p * 1.35)
        probs.append(max(0.02, min(0.98, p)))
    return tuple(probs)


def sample_pattern(
    candidates: Sequence[tuple[int, ...]],
    tension: float,
    history: Sequence[tuple[int, ...]],
    novelty: float,
    temperature: float,
    key: RNGKey,
    weights: Optional[tuple[float, ...]] = None,
) -> tuple[tuple[int, ...], RNGKey]:
    """Score pattern candidates, sample using softmax at temperature, and vary."""
    if not candidates:
        return (), key

    # Target syncopation scales positively with tension
    target_sync = 0.2 + 1.2 * tension
    if weights is None:
        total_steps = len(candidates[0])
        weights = tuple(
            metrical_weight(s, total_steps, max(1, total_steps // 4), 4)
            for s in range(total_steps)
        )

    scores: list[float] = []
    for cand in candidates:
        cand_sync = syncopation(cand, weights)
        sync_diff = abs(cand_sync - target_sync)

        # Repetition penalty vs recent patterns
        rep_penalty = 0.0
        if history:
            for past in history[-4:]:
                if past == cand:
                    rep_penalty += 1.5
                elif len(past) == len(cand):
                    hamming = sum(1 for a, b in zip(past, cand) if a != b)
                    if hamming <= 2:
                        rep_penalty += 0.8

        score = -sync_diff - (novelty * rep_penalty)
        scores.append(score)

    # Softmax sampling
    t = max(0.2, temperature)
    max_s = max(scores)
    exp_scores = [math.exp((s - max_s) / t) for s in scores]
    sum_exp = sum(exp_scores)
    probs = [es / sum_exp for es in exp_scores]

    # Draw using key
    u, key = random_unit(key)
    cum = 0.0
    selected_idx = 0
    for idx, p in enumerate(probs):
        cum += p
        if u <= cum:
            selected_idx = idx
            break

    chosen = candidates[selected_idx]
    # Apply stochastic variation
    return vary(chosen, key, p_ghost=0.08 * (1.0 + tension), p_shift=0.05 * novelty)


def vary(
    pattern: tuple[int, ...],
    key: RNGKey,
    p_ghost: float = 0.08,
    p_shift: float = 0.05,
) -> tuple[tuple[int, ...], RNGKey]:
    """Stochastically vary an onset pattern via ghost note insertion and +-1 shifts."""
    pat = list(pattern)
    n = len(pat)
    if n <= 2:
        return tuple(pat), key

    k_ghost, key = key.split()
    u, _ = random_unit(k_ghost)
    if u < p_ghost:
        # Add ghost note at a resting weak step
        u_step, _ = random_unit(k_ghost.derive("step"))
        step = int(u_step * n) % n
        if pat[step] == 0:
            pat[step] = 1

    k_shift, key = key.split()
    u_s, _ = random_unit(k_shift)
    if u_s < p_shift:
        # Shift an onset +-1 step
        onsets = [i for i, v in enumerate(pat) if v == 1]
        if onsets:
            u_pick, _ = random_unit(k_shift.derive("pick"))
            idx_to_shift = onsets[int(u_pick * len(onsets)) % len(onsets)]
            direction = 1 if (u_s * 100) % 2 == 0 else -1
            target_idx = (idx_to_shift + direction) % n
            if pat[target_idx] == 0:
                pat[idx_to_shift] = 0
                pat[target_idx] = 1

    return tuple(pat), key


def fill(
    total_steps: int,
    subbeats: int,
    fill_type: str,
    key: RNGKey,
) -> tuple[tuple[tuple[int, str, float], ...], RNGKey]:
    """Generate drum fill events for phrase-final bars.

    Returns tuple of (step_index, instrument_name, velocity).
    """
    events: list[tuple[int, str, float]] = []
    # Fill happens in the second half of the bar or last beat
    start_step = max(0, total_steps - (subbeats * 2))

    if fill_type == "snare_roll":
        # Accelerating snare roll with rising velocity
        for idx, s in enumerate(range(start_step, total_steps)):
            progress = (s - start_step) / max(1, total_steps - start_step)
            vel = 0.45 + 0.45 * progress
            events.append((s, "snare", vel))
    elif fill_type == "tom_run":
        # Descending tom run: high -> mid -> low tom -> snare
        tom_sequence = ["tom_high", "tom_mid", "tom_low", "snare"]
        fill_steps = list(range(start_step, total_steps))
        step_stride = max(1, len(fill_steps) // len(tom_sequence))
        for i, s in enumerate(fill_steps[::step_stride]):
            inst = tom_sequence[min(i, len(tom_sequence) - 1)]
            vel = 0.6 + 0.3 * (i / len(tom_sequence))
            events.append((s, inst, vel))
    elif fill_type == "silence_drop":
        # Silence in last beat, then crash on next downbeat
        # No events added during fill steps
        pass
    else:  # crash_accent
        events.append((start_step, "snare", 0.75))
        events.append((total_steps - 1, "snare", 0.85))

    return tuple(events), key.next_key()
