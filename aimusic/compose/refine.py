from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence, Tuple

from aimusic.compose.types import LeadBar
from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey


def energy(
    events: Sequence[NoteEvent],
    lead: Sequence[LeadBar],
    plan: Any,
    ticks_per_beat: int = 480,
) -> tuple[float, dict[str, float]]:
    """Compute score energy across 7 structural and acoustic terms.

    Returns:
        total_energy: float (lower is better)
        terms: dict[str, float] per-term breakdown for the manifest
    """
    if not events:
        return 100.0, {"empty_score": 100.0}

    total_beats = sum(b.beats for b in lead)
    total_ticks = total_beats * ticks_per_beat

    # 1. Clashes: simultaneous minor 2nds between lead and other melodic tracks
    lead_events = [e for e in events if e.track == "lead"]
    other_events = [e for e in events if e.track not in ("lead", "drums")]
    clash_count = 0
    for le in lead_events:
        for oe in other_events:
            # Check time overlap
            if max(le.ton, oe.ton) < min(le.toff, oe.toff):
                semitone_diff = abs(le.h - oe.h) % 12
                if semitone_diff == 1:
                    clash_count += 1
    clash_penalty = clash_count * 1.5

    # 2. Register overlap between bass and lead
    bass_events = [e for e in events if e.track == "bass"]
    overlap_count = 0
    for be in bass_events:
        for le in lead_events:
            if be.h >= le.h:
                overlap_count += 1
    overlap_penalty = overlap_count * 2.0

    # 3. Density error vs track tension arc
    target_tension = sum(b.tension for b in lead) / max(1, len(lead))
    actual_note_density = len(events) / max(1, total_beats)
    # Expected density around 3 to 6 notes per beat depending on tension
    target_density = 2.0 + 4.0 * target_tension
    density_error = abs(actual_note_density - target_density) * 1.2

    # 4. Repeated-bar rate (identical onset sets across consecutive bars)
    # Group onsets by bar
    bar_onsets: dict[int, set[int]] = {b.index: set() for b in lead}
    for e in events:
        bar_idx = e.ton // (4 * ticks_per_beat)  # approximate or exact bar grouping
        if bar_idx in bar_onsets:
            bar_onsets[bar_idx].add(e.ton % (4 * ticks_per_beat))

    repeated_bars = 0
    for b in range(len(lead) - 1):
        if bar_onsets.get(b) and bar_onsets.get(b) == bar_onsets.get(b + 1):
            repeated_bars += 1
    repeated_bar_penalty = (repeated_bars / max(1, len(lead) - 1)) * 3.0

    # 5. Longest all-track silence outside planned breaks (in beats)
    sorted_events = sorted(events, key=lambda e: e.ton)
    max_silence_ticks = 0
    last_end = 0
    for e in sorted_events:
        if e.ton > last_end:
            gap = e.ton - last_end
            if gap > max_silence_ticks:
                max_silence_ticks = gap
        last_end = max(last_end, e.toff)
    longest_silence_beats = max_silence_ticks / ticks_per_beat
    silence_penalty = max(0.0, (longest_silence_beats - 1.0) * 4.0)

    # 6. Motif recall deficit
    motif_def = getattr(plan, "motif_plan", None)
    num_motifs = len(motif_def.occurrences) if motif_def else 1
    motif_deficit_penalty = 0.0 if len(lead_events) >= num_motifs * 3 else 2.5

    # 7. Voice crossing
    comping_events = [e for e in events if e.track == "comping"]
    crossing_count = 0
    for be in bass_events:
        for ce in comping_events:
            if max(be.ton, ce.ton) < min(be.toff, ce.toff):
                if be.h > ce.h:
                    crossing_count += 1
    voice_crossing_penalty = crossing_count * 1.5

    terms = {
        "clashes": round(clash_penalty, 4),
        "register_overlap": round(overlap_penalty, 4),
        "density_error": round(density_error, 4),
        "repeated_bar_penalty": round(repeated_bar_penalty, 4),
        "longest_silence_beats": round(longest_silence_beats, 4),
        "silence_penalty": round(silence_penalty, 4),
        "motif_recall_deficit": round(motif_deficit_penalty, 4),
        "voice_crossing": round(voice_crossing_penalty, 4),
    }

    total_energy = (
        clash_penalty
        + overlap_penalty
        + density_error
        + repeated_bar_penalty
        + silence_penalty
        + motif_deficit_penalty
        + voice_crossing_penalty
    )

    return total_energy, terms


def best_of_n(
    draft_fn: Callable[[RNGKey], tuple[tuple[NoteEvent, ...], dict[str, Any]]],
    n: int,
    key: RNGKey,
    lead: Sequence[LeadBar],
    plan: Any,
) -> tuple[tuple[NoteEvent, ...], dict[str, float]]:
    """Generate n drafts with sub-keys key.derive('draft/{i}') and select the best by energy & diversity."""
    n = max(1, n)
    if n == 1:
        draft_events, _ = draft_fn(key.derive("draft/0"))
        tot_e, terms = energy(draft_events, lead, plan)
        return draft_events, terms

    drafts: list[tuple[NoteEvent, ...]] = []
    energies: list[float] = []
    all_terms: list[dict[str, float]] = []

    for i in range(n):
        draft_key = key.derive(f"draft/{i}")
        events, _ = draft_fn(draft_key)
        e_score, terms = energy(events, lead, plan)
        drafts.append(events)
        energies.append(e_score)
        all_terms.append(terms)

    # Diversity bonus: mean onset distance to other drafts
    ranked_scores: list[float] = []
    for i in range(n):
        onset_set_i = {e.ton for e in drafts[i]}
        diversity_dist = 0.0
        for j in range(n):
            if i != j:
                onset_set_j = {e.ton for e in drafts[j]}
                jaccard = len(onset_set_i & onset_set_j) / max(1, len(onset_set_i | onset_set_j))
                diversity_dist += (1.0 - jaccard)
        diversity_dist /= max(1, n - 1)
        # Combined score: lower energy is better; higher diversity is better
        combined = energies[i] - 1.5 * diversity_dist
        ranked_scores.append(combined)

    best_idx = int(min(range(n), key=lambda idx: ranked_scores[idx]))
    return drafts[best_idx], all_terms[best_idx]


def mh_refine(*args: Any, **kwargs: Any) -> None:
    """Stub for Metropolis-Hastings refinement."""
    raise NotImplementedError(
        "Metropolis-Hastings refinement is deferred in ADR-007; use best_of_n instead."
    )
