from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

from aimusic.compose.motifs import MotifDefinition, MotifOccurrence, MotifPlan, generate_seed_motif
from aimusic.compose.palettes import Palette, resolve_palette
from aimusic.compose.rhythm import euclid, load_pattern_library, sample_pattern
from aimusic.compose.texture import Texture, plan_texture
from aimusic.compose.types import ComposerConfig, LeadBar
from aimusic.core.rng import RNGKey


@dataclass(frozen=True)
class DrumPlan:
    """Pre-computed drum onset patterns per bar."""
    kick_patterns: Mapping[int, tuple[int, ...]]   # bar_index -> binary onset tuple
    snare_patterns: Mapping[int, tuple[int, ...]]  # bar_index -> binary onset tuple
    hat_patterns: Mapping[int, tuple[int, ...]]    # bar_index -> binary onset tuple


@dataclass(frozen=True)
class LeadRhythmPlan:
    """Pre-computed lead melody onset skeleton per bar."""
    skeletons: Mapping[int, tuple[int, ...]]       # bar_index -> tuple of step indices


@dataclass(frozen=True)
class ComposerPlan:
    """Immutable plan computed once up front from the lead sheet."""
    palette: Palette
    texture: Texture
    drum_plan: DrumPlan
    lead_rhythm_plan: LeadRhythmPlan
    motif_plan: MotifPlan
    groove_preferences: Mapping[str, str]


def build_composer_plan(
    lead: Sequence[LeadBar],
    cfg: ComposerConfig,
    key: RNGKey,
    plan: Optional[Any] = None,
) -> ComposerPlan:
    """Build the complete, immutable plan across all tracks before generation starts."""
    first_groove = lead[0].groove if lead else "straight"
    palette = resolve_palette(cfg.preset, groove_family=first_groove, seed=key.seed)
    texture = plan_texture(lead, palette, cfg, key.derive("texture"), plan=plan)

    kick_pats: dict[int, tuple[int, ...]] = {}
    snare_pats: dict[int, tuple[int, ...]] = {}
    hat_pats: dict[int, tuple[int, ...]] = {}
    skeletons: dict[int, tuple[int, ...]] = {}
    groove_prefs: dict[str, str] = {}

    # Pre-load rhythm patterns
    pat_lib = load_pattern_library("pop")

    subbeats = cfg.subbeats

    # 1. Drum Plan
    for bar in lead:
        total_steps = bar.beats * subbeats
        meter_key = bar.meter if bar.meter in pat_lib else "4/4"
        meter_pats = pat_lib.get(meter_key, pat_lib.get("4/4", {}))

        k_bar = key.derive(f"drum_plan/{bar.index}")
        k_kick, k_snare, k_hat = k_bar.split(3)

        # Kick
        cands_kick = meter_pats.get("kick", [])
        if cands_kick and len(cands_kick[0]) == total_steps:
            kick_tuple, _ = sample_pattern(
                [tuple(c) for c in cands_kick],
                tension=bar.tension,
                history=(),
                novelty=cfg.novelty,
                temperature=cfg.temperature,
                key=k_kick,
            )
        else:
            kick_tuple = euclid(bar.beats, total_steps)

        # Snare (backbeat)
        cands_snare = meter_pats.get("snare", [])
        if cands_snare and len(cands_snare[0]) == total_steps:
            snare_tuple, _ = sample_pattern(
                [tuple(c) for c in cands_snare],
                tension=bar.tension,
                history=(),
                novelty=cfg.novelty,
                temperature=cfg.temperature,
                key=k_snare,
            )
        else:
            snare_list = [0] * total_steps
            if bar.beats == 4:
                snare_list[1 * subbeats] = 1
                snare_list[3 * subbeats] = 1
            elif bar.beats == 3:
                snare_list[1 * subbeats] = 1
            snare_tuple = tuple(snare_list)

        # Hat
        cands_hat = meter_pats.get("hat", [])
        if cands_hat and len(cands_hat[0]) == total_steps:
            hat_tuple, _ = sample_pattern(
                [tuple(c) for c in cands_hat],
                tension=bar.tension,
                history=(),
                novelty=cfg.novelty,
                temperature=cfg.temperature,
                key=k_hat,
            )
        else:
            hat_tuple = euclid(total_steps // 2, total_steps)

        kick_pats[bar.index] = kick_tuple
        snare_pats[bar.index] = snare_tuple
        hat_pats[bar.index] = hat_tuple

        # Lead rhythm skeleton
        # Onsets on strong beats with breathing rests near phrase ends
        lead_onsets = [0]
        if bar.beats >= 3:
            lead_onsets.append(2 * subbeats)
        if bar.tension > 0.5:
            lead_onsets.append(subbeats)
            if bar.beats >= 4:
                lead_onsets.append(3 * subbeats)
        lead_onsets.sort()
        skeletons[bar.index] = tuple(lead_onsets)

        if bar.section not in groove_prefs:
            groove_prefs[bar.section] = bar.groove

    drum_plan = DrumPlan(
        kick_patterns=kick_pats,
        snare_patterns=snare_pats,
        hat_patterns=hat_pats,
    )
    lead_rhythm_plan = LeadRhythmPlan(skeletons=skeletons)

    # 2. Motif Plan
    seed_motif = generate_seed_motif(key.derive("motif_seed"))
    motif_defs = {seed_motif.name: seed_motif}
    occurrences: list[MotifOccurrence] = []

    # State motif on first bar of theme / return sections
    for bar in lead:
        sec = bar.section.lower()
        if "theme" in sec or bar.index == 0:
            occurrences.append(MotifOccurrence(bar_index=bar.index, motif_name="primary", operator_name="exact"))
        elif "bridge" in sec:
            occurrences.append(MotifOccurrence(bar_index=bar.index, motif_name="primary", operator_name="invert"))
        elif "return" in sec:
            occurrences.append(MotifOccurrence(bar_index=bar.index, motif_name="primary", operator_name="sequence", operator_param=2))

    motif_plan = MotifPlan(definitions=motif_defs, occurrences=tuple(occurrences))

    return ComposerPlan(
        palette=palette,
        texture=texture,
        drum_plan=drum_plan,
        lead_rhythm_plan=lead_rhythm_plan,
        motif_plan=motif_plan,
        groove_preferences=groove_prefs,
    )
