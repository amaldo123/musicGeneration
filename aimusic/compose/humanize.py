from __future__ import annotations

import math
from typing import Sequence, Tuple

from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey, random_unit


def humanize_events(
    events: Sequence[NoteEvent],
    humanize_amount: float,
    key: RNGKey,
    groove_family: str = "straight",
    tempo_bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> tuple[NoteEvent, ...]:
    """Apply micro-timing jitter, swing, strum, and velocity dynamics to note events.

    Skipped when humanize_amount == 0.0 to guarantee tick-exact determinism.
    Guarantees that all output events satisfy: 0 <= ton < toff.
    """
    if humanize_amount <= 0.0 or not events:
        return tuple(events)

    ticks_per_ms = (ticks_per_beat * tempo_bpm) / 60000.0

    # Swing ratio
    swing_ratio = 0.5
    if groove_family == "swing":
        swing_ratio = 0.66
    elif groove_family == "light":
        swing_ratio = 0.58

    # Sort events by ton, then track
    sorted_events = sorted(events, key=lambda e: (e.ton, e.track, e.h))

    # Identify chords for strum offsets (notes starting at identical tick in same track)
    chord_groups: dict[tuple[int, str], list[int]] = {}
    for idx, e in enumerate(sorted_events):
        k_chord = (e.ton, e.track)
        chord_groups.setdefault(k_chord, []).append(idx)

    strum_delays: dict[int, int] = {}
    for (t_on, track), idxs in chord_groups.items():
        if len(idxs) > 1 and track in ("comping", "brass"):
            # Strum: stagger notes upward by 8-16 ms
            base_delay_ticks = int(12.0 * ticks_per_ms * humanize_amount)
            # Sort indices by pitch
            sorted_idxs = sorted(idxs, key=lambda i: sorted_events[i].h)
            for rank, event_idx in enumerate(sorted_idxs):
                strum_delays[event_idx] = rank * base_delay_ticks

    humanized: list[NoteEvent] = []
    k = key

    for idx, e in enumerate(sorted_events):
        k_jitter, k = k.split()
        u1, k_jitter = random_unit(k_jitter)
        u2, _ = random_unit(k_jitter)

        # Box-Muller Gaussian jitter (sigma ~ 6ms scaled by humanize)
        # Drums receive tighter jitter (~2ms)
        sigma_ms = 3.0 * humanize_amount if e.track == "drums" else 7.0 * humanize_amount
        sigma_ticks = max(1.0, sigma_ms * ticks_per_ms)
        r = math.sqrt(max(1e-9, -2.0 * math.log(max(1e-9, u1))))
        theta = 2.0 * math.pi * u2
        jitter_ticks = int(r * math.cos(theta) * sigma_ticks)

        strum_tick = strum_delays.get(idx, 0)
        new_ton = max(0, e.ton + jitter_ticks + strum_tick)

        # Articulation adjustments
        base_duration = max(1, e.toff - e.ton)
        if e.track == "pad":
            # Legato hold
            dur = max(base_duration, int(base_duration * 1.05))
        elif e.track == "brass":
            # Crisp staccato / marcato
            dur = max(ticks_per_beat // 4, int(base_duration * 0.85))
        else:
            dur = base_duration

        new_toff = max(new_ton + 1, new_ton + dur)

        # Velocity shaping
        vel_jitter = (u1 - 0.5) * 0.08 * humanize_amount
        new_vel = min(0.99, max(0.20, e.v + vel_jitter))

        humanized.append(
            NoteEvent(
                ton=new_ton,
                toff=new_toff,
                h=e.h,
                v=round(new_vel, 3),
                track=e.track,
                e=e.e,
            )
        )

    # Re-sort and return
    humanized.sort(key=lambda ev: (ev.ton, ev.track, ev.h))
    return tuple(humanized)
