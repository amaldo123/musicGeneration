from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Tuple

from aimusic.compose.palettes import Palette
from aimusic.compose.types import ComposerConfig, LeadBar
from aimusic.core.rng import RNGKey, random_unit


@dataclass(frozen=True)
class Texture:
    """Matrix of assigned roles per track per bar."""
    roles: Mapping[str, tuple[str, ...]]  # track_name -> tuple of roles across bars
    active_counts: tuple[int, ...]        # Number of active tracks in each bar

    def is_active(self, track: str, bar_idx: int) -> bool:
        track_roles = self.roles.get(track, ())
        if bar_idx < len(track_roles):
            return track_roles[bar_idx] != "off"
        return False

    def role_at(self, track: str, bar_idx: int) -> str:
        track_roles = self.roles.get(track, ())
        if bar_idx < len(track_roles):
            return track_roles[bar_idx]
        return "off"


def plan_texture(
    bars: Sequence[LeadBar],
    palette: Palette,
    cfg: ComposerConfig,
    key: RNGKey,
    plan: Optional[Any] = None,
) -> Texture:
    """Plan the arrangement texture (track activation and roles) across all bars."""
    if not bars:
        return Texture(roles={}, active_counts=())

    total_bars = len(bars)
    track_names = [inst.name for inst in palette.instruments]
    roles_matrix: dict[str, list[str]] = {t: ["off"] * total_bars for t in track_names}

    # Find peak tension bar(s)
    max_tension = max(b.tension for b in bars)
    is_peak_bar = [b.tension >= max_tension - 0.05 for b in bars]

    # Pre-peak break detection
    has_break_bar = [False] * total_bars
    for b_idx in range(total_bars - 1):
        if not is_peak_bar[b_idx] and is_peak_bar[b_idx + 1] and bars[b_idx].boundary_lvl >= 1:
            has_break_bar[b_idx] = True

    current_active: set[str] = set()
    prev_section = ""

    for bar_idx, bar in enumerate(bars):
        sec = bar.section.lower()
        is_sec_start = (sec != prev_section)
        prev_section = sec

        bar_roles: dict[str, str] = {t: "off" for t in track_names}

        if has_break_bar[bar_idx]:
            # Break bar: pad + lead only
            bar_roles["pad"] = "pad"
            bar_roles["lead"] = "solo"
        elif "intro" in sec:
            # Intro: pad + one pulse (comping or bass)
            bar_roles["pad"] = "pad"
            bar_roles["comping"] = "pulse"
        elif is_peak_bar[bar_idx] or "peak" in sec or bar.tension >= 0.75:
            # Peak section: all layers + fills (at least 4 active tracks)
            bar_roles["drums"] = "fill" if bar.boundary_lvl >= 2 else "groove"
            bar_roles["bass"] = "groove"
            bar_roles["comping"] = "stab" if bar.tension > 0.8 else "groove"
            bar_roles["lead"] = "solo"
            bar_roles["counter"] = "counter"
            bar_roles["pad"] = "pad"
            bar_roles["brass"] = "accent" if bar.boundary_lvl >= 1 else "off"
        elif "bridge" in sec or "development" in sec:
            # Bridge: drop a layer (e.g. comping or lead) + add counter
            bar_roles["drums"] = "groove"
            bar_roles["bass"] = "groove"
            bar_roles["counter"] = "counter"
            bar_roles["pad"] = "pad"
            bar_roles["comping"] = "arp"
        elif "outro" in sec:
            # Outro: remove layers from the top
            bar_roles["pad"] = "pad"
            bar_roles["bass"] = "groove"
            bar_roles["comping"] = "pulse"
        else:  # theme / default
            # Theme: rhythm section + lead
            bar_roles["drums"] = "groove"
            bar_roles["bass"] = "groove"
            bar_roles["comping"] = "groove"
            bar_roles["lead"] = "solo"
            if bar.tension > 0.6:
                bar_roles["pad"] = "pad"

        # Cap simultaneous active tracks at cfg.layers
        active_in_bar = [t for t, r in bar_roles.items() if r != "off"]
        if len(active_in_bar) > cfg.layers:
            # Sort by palette entry priority (drop lowest priority first)
            inst_priority = {inst.name: inst.entry_priority for inst in palette.instruments}
            sorted_active = sorted(active_in_bar, key=lambda t: inst_priority.get(t, 99))
            for to_drop in sorted_active[cfg.layers:]:
                bar_roles[to_drop] = "off"

        for t in track_names:
            roles_matrix[t][bar_idx] = bar_roles.get(t, "off")

    active_counts = tuple(
        sum(1 for t in track_names if roles_matrix[t][b] != "off")
        for b in range(total_bars)
    )

    return Texture(
        roles={t: tuple(roles_matrix[t]) for t in track_names},
        active_counts=active_counts,
    )
