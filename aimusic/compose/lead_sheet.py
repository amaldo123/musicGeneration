from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

from aimusic.compose.types import ChordSpan, LeadBar
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import Vocabularies
from aimusic.decode import interpolate_arc
from aimusic.experimental.long_form import scale_pitch_classes as get_scale_pcs


def lead_sheet_from_path(
    path: Sequence[BeatState],
    vocabularies: Vocabularies,
    sections: Optional[Sequence[Any]] = None,
    plan: Optional[Any] = None,
    edo: int = 12,
) -> tuple[LeadBar, ...]:
    """Convert a BeatState path into an immutable sequence of LeadBars."""
    if not path:
        raise ValueError("path must not be empty.")

    # 1. Partition beats into bars based on beat_in_bar and meter definitions
    bars_states: list[list[tuple[int, BeatState]]] = []
    current_bar: list[tuple[int, BeatState]] = []

    for beat_index, state in enumerate(path):
        if beat_index > 0 and state.beat_in_bar == 0:
            if current_bar:
                bars_states.append(current_bar)
                current_bar = []
        current_bar.append((beat_index, state))
    if current_bar:
        bars_states.append(current_bar)

    # 2. Extract motif cues if available
    motif_map: dict[int, str] = {}
    if plan is not None and getattr(plan, "motifs", None):
        try:
            from aimusic.experimental.long_form import motif_schedule
            schedule = motif_schedule(plan)
            for item in schedule:
                if len(item) >= 3:
                    beat_idx, motif_name, _ = item[:3]
                    motif_map[int(beat_idx)] = str(motif_name)
        except Exception:
            pass

    lead_bars: list[LeadBar] = []

    for bar_idx, bar in enumerate(bars_states):
        first_beat_idx, first_state = bar[0]
        bar_beats = len(bar)

        # Meter & groove
        meter_tok = vocabularies.meters.token_for_id(first_state.meter_id)
        meter_name = meter_tok.label
        groove_tok = vocabularies.grooves.token_for_id(first_state.groove_id)
        groove_name = groove_tok.family

        # Section lookup
        sec = next(
            (s for s in sections or () if getattr(s, "start_time", 0) <= first_beat_idx < getattr(s, "end_time", 0)),
            None,
        )
        sec_name = getattr(sec, "name", "default") if sec is not None else "default"

        # Tension calculation
        bar_tension = 0.5
        track_tensions: list[tuple[str, float]] = []
        if sec is not None:
            span = max(1, getattr(sec, "end_time", 1) - getattr(sec, "start_time", 0) - 1)
            pos = (first_beat_idx - getattr(sec, "start_time", 0)) / span
            sec_arc = tuple(getattr(sec, "target_tension_arc", ()))
            if sec_arc:
                bar_tension = interpolate_arc(sec_arc, pos)
            for track_name, track_arc in getattr(sec, "track_tension_arcs", ()):
                t_arc = tuple(track_arc)
                if t_arc:
                    track_tensions.append((track_name, interpolate_arc(t_arc, pos)))

        boundary_lvl = max(s.boundary_lvl for _, s in bar)

        # Scale pitch classes
        scale_pcs: tuple[int, ...] = ()
        if plan is not None and getattr(plan, "scale_pitch_classes", None):
            scale_pcs = tuple(plan.scale_pitch_classes)
        elif sec is not None and getattr(sec, "target_key_id", None) is not None:
            tonic = getattr(sec, "target_key_id", 0) % edo
            try:
                scale_pcs = get_scale_pcs("major", tonic, edo)
            except Exception:
                scale_pcs = tuple(range(edo))
        else:
            scale_pcs = tuple(range(edo))

        # Chords & ChordSpans within bar
        chords: list[ChordSpan] = []
        current_span_start = 0
        current_chord_tok = vocabularies.chords.token_for_id(first_state.chord_id)
        current_role_tok = vocabularies.roles.token_for_id(first_state.role_id)
        span_length = 0

        for rel_beat, (_, state) in enumerate(bar):
            chord_tok = vocabularies.chords.token_for_id(state.chord_id)
            role_tok = vocabularies.roles.token_for_id(state.role_id)
            if rel_beat > 0 and (chord_tok.id != current_chord_tok.id or role_tok.label != current_role_tok.label):
                chords.append(
                    ChordSpan(
                        start_beat=current_span_start,
                        length=span_length,
                        root_pc=current_chord_tok.root_pc,
                        quality=current_chord_tok.quality,
                        role=current_role_tok.label,
                    )
                )
                current_span_start = rel_beat
                current_chord_tok = chord_tok
                current_role_tok = role_tok
                span_length = 1
            else:
                span_length += 1

        chords.append(
            ChordSpan(
                start_beat=current_span_start,
                length=span_length,
                root_pc=current_chord_tok.root_pc,
                quality=current_chord_tok.quality,
                role=current_role_tok.label,
            )
        )

        # Cadence derivation
        cadence: Optional[str] = None
        has_cad_role = any(vocabularies.roles.token_for_id(s.role_id).label == "cad" for _, s in bar)
        if boundary_lvl >= 2 or has_cad_role:
            last_chord = chords[-1]
            if last_chord.role == "cad":
                cadence = "authentic" if last_chord.quality in ("maj", "maj7") else "half"
            elif boundary_lvl >= 3:
                cadence = "authentic"
            else:
                cadence = "half"

        # Motif cue
        motif_cue = motif_map.get(first_beat_idx)

        lead_bars.append(
            LeadBar(
                index=bar_idx,
                section=sec_name,
                beats=bar_beats,
                meter=meter_name,
                chords=tuple(chords),
                tension=bar_tension,
                track_tension=tuple(track_tensions),
                boundary_lvl=boundary_lvl,
                groove=groove_name,
                scale_pcs=scale_pcs,
                edo=edo,
                cadence=cadence,
                motif_cue=motif_cue,
            )
        )

    return tuple(lead_bars)
