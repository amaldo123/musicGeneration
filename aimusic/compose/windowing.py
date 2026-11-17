from __future__ import annotations

from typing import Optional, Sequence, Tuple

from aimusic.compose.types import LeadBar, PhraseWindow


def split_phrases(
    lead: Sequence[LeadBar],
    phrase_bars: int = 4,
    ticks_per_beat: int = 480,
    subbeats: int = 4,
) -> tuple[PhraseWindow, ...]:
    """Group LeadBars into multi-bar PhraseWindows.

    Closes a phrase when boundary_lvl >= 2, at section boundaries, or when
    the phrase reaches phrase_bars.
    """
    if not lead:
        return ()

    phrases: list[PhraseWindow] = []
    current_bars: list[LeadBar] = []
    phrase_index = 0
    running_start_beat = 0

    lead_list = list(lead)
    total_bars = len(lead_list)

    for i, bar in enumerate(lead_list):
        current_bars.append(bar)
        is_last_bar = (i == total_bars - 1)
        next_bar = lead_list[i + 1] if not is_last_bar else None

        # Determine if we should close this phrase
        section_changing = (next_bar is not None and next_bar.section != bar.section)
        reached_max_bars = (len(current_bars) >= phrase_bars)
        has_boundary_cadence = (bar.boundary_lvl >= 2)

        if is_last_bar or reached_max_bars or has_boundary_cadence or section_changing:
            phrases.append(
                PhraseWindow(
                    bars=tuple(current_bars),
                    phrase_index=phrase_index,
                    next_bar=next_bar,
                    ticks_per_beat=ticks_per_beat,
                    subbeats=subbeats,
                    start_beat=running_start_beat,
                )
            )
            phrase_index += 1
            running_start_beat += sum(b.beats for b in current_bars)
            current_bars = []

    return tuple(phrases)
