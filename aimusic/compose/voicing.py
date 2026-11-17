from __future__ import annotations

import itertools
import math
from typing import Optional, Sequence, Tuple

from aimusic.compose.types import ChordSpan
from aimusic.core.rng import RNGKey, random_unit
from aimusic.theory.tonal import chord_pitch_classes


def enumerate_voicings(
    chord: ChordSpan,
    register: tuple[int, int],
    edo: int = 12,
    max_voices: int = 4,
) -> tuple[tuple[int, ...], ...]:
    """Enumerate candidate voicings in pitch space within the instrument's register."""
    low, high = register
    pcs = tuple(sorted(chord_pitch_classes(chord.root_pc, chord.quality, edo)))
    if not pcs:
        pcs = (chord.root_pc % edo,)

    # Find all pitches in register matching chord pitch classes
    available: dict[int, list[int]] = {p_class: [] for p_class in pcs}
    for pitch in range(low, high + 1):
        p_class = pitch % edo
        if p_class in available:
            available[p_class].append(pitch)

    # If any chord tone is missing from the register, fill from closest octave
    for p_class, p_list in available.items():
        if not p_list:
            base = low + p_class
            while base <= high:
                p_list.append(base)
                base += edo
            if not p_list:
                p_list.append(low)

    # Generate 3-voice and 4-voice combinations
    candidates: list[tuple[int, ...]] = []
    # Base triads / tetrads
    keys = list(available.keys())
    if len(keys) >= 3:
        product_iter = itertools.product(*(available[k] for k in keys[:max_voices]))
        for combo in itertools.islice(product_iter, 48):
            sorted_combo = tuple(sorted(combo))
            if high >= sorted_combo[-1] and sorted_combo[0] >= low:
                candidates.append(sorted_combo)

    # Add inversions and octave doublings if candidates are scarce
    if len(candidates) < 6:
        root_pitches = available.get(chord.root_pc % edo, [low])
        for r_p in root_pitches:
            combo = tuple(sorted({r_p, min(high, r_p + round(4 * edo / 12)), min(high, r_p + round(7 * edo / 12))}))
            if len(combo) >= 2:
                candidates.append(combo)

    # Deduplicate and return
    unique = tuple(dict.fromkeys(candidates))
    return unique if unique else ((low, min(high, low + round(7 * edo / 12))),)


def voicing_transition_cost(
    v1: tuple[int, ...],
    v2: tuple[int, ...],
    register: tuple[int, int],
) -> float:
    """Evaluate voice-leading distance, spread, and register pull."""
    low, high = register
    center = (low + high) / 2.0

    # 1. Total voice movement cost
    # Pad shorter voicing by duplicating root/bass
    l1, l2 = len(v1), len(v2)
    s1 = list(v1)
    s2 = list(v2)
    while len(s1) < len(s2):
        s1.append(s1[0])
    while len(s2) < len(s1):
        s2.append(s2[0])
    s1.sort()
    s2.sort()

    movement = sum(abs(a - b) for a, b in zip(s1, s2))

    # 2. Spread penalty
    spread = s2[-1] - s2[0]
    spread_penalty = 0.0
    if spread > 26:
        spread_penalty = (spread - 26) * 1.5
    elif spread < 8:
        spread_penalty = (8 - spread) * 2.0

    # 3. Register pull penalty (keep voices near comfort zone of the instrument)
    avg_pitch = sum(s2) / len(s2)
    register_penalty = abs(avg_pitch - center) * 0.15

    return movement + spread_penalty + register_penalty


def choose_voicings(
    chords: Sequence[ChordSpan],
    initial_voicing: tuple[int, ...],
    register: tuple[int, int],
    edo: int = 12,
    temperature: float = 1.0,
    key: Optional[RNGKey] = None,
) -> tuple[tuple[tuple[int, ...], ...], RNGKey]:
    """Forward-Filtering Backward-Sampling (FFBS) for smooth voice leading across chords."""
    if key is None:
        key = RNGKey(42)

    if not chords:
        return (), key

    # Enumerate candidate voicings per chord
    layer_candidates = [
        enumerate_voicings(chord, register, edo) for chord in chords
    ]

    T = len(chords)
    if T == 1:
        cands = layer_candidates[0]
        if not initial_voicing:
            return (cands[0],), key
        costs = [voicing_transition_cost(initial_voicing, c, register) for c in cands]
        best_cand = min(zip(cands, costs), key=lambda x: x[1])[0]
        return (best_cand,), key

    # Forward pass: log-potentials / costs
    # forward_costs[t][cand_idx]
    forward_costs: list[list[float]] = []

    # t = 0
    init_costs = []
    for c in layer_candidates[0]:
        cost = voicing_transition_cost(initial_voicing, c, register) if initial_voicing else 0.0
        init_costs.append(cost)
    forward_costs.append(init_costs)

    for t in range(1, T):
        prev_costs = forward_costs[t - 1]
        prev_cands = layer_candidates[t - 1]
        curr_cands = layer_candidates[t]
        curr_costs: list[float] = []

        for curr_c in curr_cands:
            best_prev = min(
                prev_costs[p_idx] + voicing_transition_cost(prev_c, curr_c, register)
                for p_idx, prev_c in enumerate(prev_cands)
            )
            curr_costs.append(best_prev)
        forward_costs.append(curr_costs)

    # Backward sampling pass
    chosen: list[tuple[int, ...]] = [()] * T
    temp = max(0.2, temperature)

    # Sample last state T - 1
    last_costs = forward_costs[-1]
    min_c = min(last_costs)
    log_probs = [-(c - min_c) / temp for c in last_costs]
    exp_p = [math.exp(lp) for lp in log_probs]
    sum_exp = sum(exp_p)
    probs = [ep / sum_exp for ep in exp_p]

    u, key = random_unit(key)
    cum = 0.0
    sel_idx = 0
    for idx, p in enumerate(probs):
        cum += p
        if u <= cum:
            sel_idx = idx
            break
    chosen[-1] = layer_candidates[-1][sel_idx]
    curr_idx = sel_idx

    for t in range(T - 2, -1, -1):
        next_cand = chosen[t + 1]
        prev_cands = layer_candidates[t]
        prev_costs = forward_costs[t]

        step_costs = [
            prev_costs[p_idx] + voicing_transition_cost(prev_c, next_cand, register)
            for p_idx, prev_c in enumerate(prev_cands)
        ]
        min_sc = min(step_costs)
        log_probs = [-(sc - min_sc) / temp for sc in step_costs]
        exp_p = [math.exp(lp) for lp in log_probs]
        sum_exp = sum(exp_p)
        probs = [ep / sum_exp for ep in exp_p]

        u, key = random_unit(key)
        cum = 0.0
        sel_idx = 0
        for idx, p in enumerate(probs):
            cum += p
            if u <= cum:
                sel_idx = idx
                break
        chosen[t] = layer_candidates[t][sel_idx]

    return tuple(chosen), key
