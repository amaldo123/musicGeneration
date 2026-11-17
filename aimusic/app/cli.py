import argparse
import dataclasses
import importlib
import json
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from aimusic.core.diagnostics import (
    RunManifest,
    SBDiagnostics,
    StructuralDiagnostics,
    TimelineEvent,
)
from aimusic.core.config import (
    DecodeConfig,
    EDOConfig,
    MicrotonalRendering,
    PlanConfig,
    PriorWeights,
    SBConfig,
    SectioningStrategy,
    StyleConfig,
)
from aimusic.core.core_types import Score, ScoreValidationError
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_GROOVE_FAMILIES, DEFAULT_METER_SIGNATURES, build_tonal_context
from aimusic.decode import decode_path_to_score
from aimusic.planning.plans import MethodARunConfig, PlanningSection, run_method_a
from aimusic.render import TrackInstrumentConfig, render_midi
from aimusic.scoring.priors import NullPrior, Prior
from aimusic.render.package import write_render_package
from aimusic.scoring.tension import (
    compare_tension_curves,
    realized_tension_curve,
    target_tension_curve,
)
from aimusic.theory.edo import EDO


def _json_ready(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_ready(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_ready(item) for item in value]
    if hasattr(value, "value"):
        enum_value = getattr(value, "value", None)
        if isinstance(enum_value, str):
            return enum_value
    return value


def _segment_timeline(values: Iterable[str]) -> list[TimelineEvent]:
    items = tuple(values)
    if not items:
        return []
    events: list[TimelineEvent] = []
    start = 0
    current = items[0]
    for index, label in enumerate(items[1:], start=1):
        if label == current:
            continue
        events.append(TimelineEvent(float(start), float(index), current))
        start = index
        current = label
    events.append(TimelineEvent(float(start), float(len(items)), current))
    return events


def _build_structural_diagnostics(
    path: tuple[Any, ...],
    vocabularies: Any,
    edo: int,
    sections: tuple[PlanningSection, ...] = (),
) -> StructuralDiagnostics:
    decoded_states = path[:-1] if len(path) > 1 else path
    key_labels = [vocabularies.keys.token_for_id(state.key_id).label for state in decoded_states]
    chord_labels = [vocabularies.chords.token_for_id(state.chord_id).label for state in decoded_states]
    role_labels = [vocabularies.roles.token_for_id(state.role_id).label for state in decoded_states]
    groove_labels = [vocabularies.grooves.token_for_id(state.groove_id).label for state in decoded_states]
    boundaries = [float(index) for index, state in enumerate(decoded_states) if state.boundary_lvl > 0]

    tension_curve = realized_tension_curve(decoded_states, vocabularies, edo)
    tension_target_curve = target_tension_curve(sections) if sections else []
    deviation = (
        compare_tension_curves(tension_target_curve, tension_curve, sections)
        if tension_target_curve
        else None
    )

    return StructuralDiagnostics(
        key_timeline=_segment_timeline(key_labels),
        chord_timeline=_segment_timeline(chord_labels),
        role_timeline=_segment_timeline(role_labels),
        groove_timeline=_segment_timeline(groove_labels),
        boundaries=boundaries,
        tension_curve=tension_curve,
        target_tension_curve=tension_target_curve,
        tension_deviation=dataclasses.asdict(deviation) if deviation is not None else {},
    )


def _build_edo(args: argparse.Namespace) -> EDO:
    return EDO(
        EDOConfig(
            n=args.edo,
            base_tuning=args.base_tuning,
            pitch_bend_range=args.pitch_bend_range,
            microtonal_rendering_method=MicrotonalRendering[args.rendering_method],
        )
    )


def _parse_track_program(value: str) -> tuple[str, int]:
    track_name, separator, program_text = value.partition("=")
    if not separator or not track_name.strip():
        raise argparse.ArgumentTypeError("track program must be in the form track=program.")
    try:
        program = int(program_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("program must be an integer.") from exc
    if program < 0 or program > 127:
        raise argparse.ArgumentTypeError("program must be in MIDI range 0..127.")
    return track_name.strip(), program


def _git_revision() -> str | None:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip() or None
    except Exception:
        return None


def _build_track_instruments(args: argparse.Namespace, instrument_layers=()) -> dict[str, TrackInstrumentConfig]:
    instruments: dict[str, TrackInstrumentConfig] = {}
    for track_name, program in getattr(args, "track_program", ()):
        instruments[track_name.strip().lower()] = TrackInstrumentConfig(program=program)
    for track_name in getattr(args, "drum_track", ()):
        normalized = track_name.strip().lower()
        existing = instruments.get(normalized)
        instruments[normalized] = TrackInstrumentConfig(
            program=None if existing is None else existing.program,
            is_drum=True,
        )
    for layer in instrument_layers:
        instruments.setdefault(layer.track_name.strip().lower(),
                               TrackInstrumentConfig(program=layer.program))
    if getattr(args, "composer", "legacy") == "layered":
        from aimusic.compose.palettes import resolve_palette
        palette = resolve_palette(
            getattr(args, "preset", "auto"),
            groove_family=getattr(args, "groove_family", "straight"),
            seed=getattr(args, "seed", 42) or 42,
        )
        for inst in palette.instruments:
            name = inst.name.strip().lower()
            if name not in instruments:
                instruments[name] = TrackInstrumentConfig(
                    program=None if name == "drums" else inst.gm_program,
                    is_drum=(name == "drums"),
                )
    return instruments


def handle_generate(args: argparse.Namespace) -> None:
    """Run the current Method A pipeline and export score, MIDI, and manifest artifacts."""
    if getattr(args, "seed", None) is None:
        args.seed = secrets.randbits(31)
        print(f"seed={args.seed}")
    rolling_override = getattr(args, "rolling_strength", None)
    if rolling_override is not None and not 0.0 <= rolling_override <= 1.0:
        print("Error: --rolling-strength must be in [0, 1].", file=sys.stderr)
        sys.exit(1)
    from aimusic.experimental.long_form import (
        LongFormPlan,
        beats_for_duration,
        generate_automatic_plan,
    )
    requested_horizon = getattr(args, "max_horizon_per_solve", None)
    plan_section_beats = min(32, requested_horizon) if requested_horizon else 32
    requested_beats = args.beats
    if requested_beats is None:
        try:
            requested_beats = beats_for_duration(
                getattr(args, "duration_minutes", 5.0), args.tempo_bpm, args.meter
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    args.beats = requested_beats
    experiment_plan = None
    authored_sections = None
    if getattr(args, "experimental_plan_file", None):
        if getattr(args, "sections", None):
            print("Error: use either --sections or --experimental-plan-file.", file=sys.stderr)
            sys.exit(1)
        plan_data = _load_json_file(Path(args.experimental_plan_file), kind="experimental plan")
        experiment_plan = LongFormPlan.from_dict(
            plan_data, total_beats=requested_beats
        ).with_bounded_sections(plan_section_beats)
        if experiment_plan.meter != args.meter:
            print(f"Error: plan meter {experiment_plan.meter} must match --meter {args.meter}.", file=sys.stderr)
            sys.exit(1)
        args.beats = experiment_plan.total_beats
        if getattr(args, "rolling_strength", None) is not None:
            rolling_sections = experiment_plan.rolling_sections
            if float(args.rolling_strength) > 0 and not rolling_sections:
                rolling_sections = ("bridge",) if "bridge" in {s.name for s in experiment_plan.sections} else (
                    experiment_plan.sections[-1].name,
                )
            experiment_plan = dataclasses.replace(
                experiment_plan, rolling_sections=rolling_sections,
                rolling_strength=float(args.rolling_strength),
            )
        authored_sections = experiment_plan.sections
    style_config = StyleConfig(
        allowed_meters=(args.meter,),
        groove_families=(args.groove_family,),
    )
    if experiment_plan is None:
        experiment_plan = generate_automatic_plan(
            total_beats=args.beats, meter=args.meter, seed=args.seed,
            vocabularies=build_tonal_context(args.edo, style_config).vocabularies,
            rolling_strength=0.42 if rolling_override is None else float(rolling_override),
            section_names=getattr(args, "sections", None),
            max_section_beats=plan_section_beats,
            scale_mode=getattr(args, "scale_mode", "auto"),
            progression_template=getattr(args, "progression_template", "auto"),
            orchestration=getattr(args, "orchestration", "auto"),
        )
        authored_sections = experiment_plan.sections
    elif experiment_plan is not None and rolling_override is not None:
        experiment_plan = dataclasses.replace(
            experiment_plan, rolling_strength=float(rolling_override)
        )
        authored_sections = experiment_plan.sections
    decode_config = DecodeConfig(
        subbeats_per_beat=args.subbeats_per_beat,
        drum_density=args.drum_density,
        bass_density=args.bass_density,
        comping_density=args.comping_density,
        lead_density=args.lead_density,
        # Independent named RNG streams keep bass, lead, and drum rests from
        # aligning on the same fixed beat-index activation value.
        deterministic_activation=False,
    )
    is_layered = (getattr(args, "composer", "legacy") == "layered")
    use_sampling = (not getattr(args, "use_map", False)) if is_layered else getattr(args, "sample_path", False)
    run_config = MethodARunConfig(
        total_beats=args.beats,
        seed=args.seed,
        use_sampling=use_sampling,
        style_config=style_config,
        decode_config=decode_config,
        prior_weights=PriorWeights(
            lambda_data=getattr(args, "lambda_data", PriorWeights().lambda_data),
            lambda_gttm=getattr(args, "lambda_gttm", PriorWeights().lambda_gttm),
        ),
        edo=args.edo,
        plan_config=PlanConfig(
            sectioning_strategy=(SectioningStrategy.SECTION_WISE if (getattr(args, "sections", None) or experiment_plan)
                                 else SectioningStrategy.SINGLE_PASS),
            section_names=(tuple(section.name for section in authored_sections)
                           if authored_sections is not None else tuple(getattr(args, "sections", None) or ())),
        ),
        sb_config=SBConfig(horizon_t=args.beats,
                           max_horizon_per_solve=(getattr(args, "max_horizon_per_solve", None)
                               or (max(section.end_time - section.start_time for section in authored_sections)
                                   if authored_sections is not None else None))),
        sections=authored_sections,
    )
    prior: Prior | None = (
        NullPrior() if getattr(args, "null_prior", False) else None
    )
    prior_bundle = getattr(args, "prior_bundle", None)
    if prior_bundle:
        try:
            from aimusic.ml.inference import load_trained_neural_prior
        except ImportError:
            print(
                "Error: --prior-bundle requires optional ML dependencies.\n"
                "Install with: pip install -e '.[ml]'",
                file=sys.stderr,
            )
            sys.exit(1)
        prior = load_trained_neural_prior(prior_bundle)
    realized_harmony = {}
    harmony_prior = None
    if experiment_plan is not None and experiment_plan.harmony:
        from aimusic.experimental.long_form import HarmonyPrior
        harmony_prior = HarmonyPrior(
            NullPrior() if prior is None else prior,
            experiment_plan, build_tonal_context(args.edo, style_config).vocabularies,
            key=RNGKey(args.seed).derive("experimental.harmony"),
        )
        prior = harmony_prior
    plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=args.seed), prior=prior)
    if harmony_prior is not None:
        realized_harmony = harmony_prior.realize_path(plan_result.path)
    if experiment_plan is None and getattr(args, "rolling_strength", None) is not None and args.rolling_strength > 0:
        from aimusic.experimental.long_form import LongFormPlan
        section_names = {section.name for section in plan_result.endpoints.sections}
        rolling_sections = ("bridge",) if "bridge" in section_names else (plan_result.endpoints.sections[-1].name,)
        experiment_plan = LongFormPlan(
            meter=args.meter, sections=plan_result.endpoints.sections,
            rolling_sections=rolling_sections, rolling_strength=float(args.rolling_strength),
        )
    lead_generator = None
    drum_generator = None
    motif_trace = ()
    if experiment_plan is not None and experiment_plan.motifs:
        from aimusic.experimental.long_form import build_motif_lead_generator, motif_schedule
        lead_generator = build_motif_lead_generator(experiment_plan)
        motif_trace = motif_schedule(experiment_plan)
    if experiment_plan is not None and experiment_plan.rolling_sections:
        from aimusic.experimental.long_form import build_rolling_drum_generator
        drum_generator = build_rolling_drum_generator(experiment_plan)
    composer_diag: dict[str, Any] = {}
    from aimusic.compose.types import ComposerConfig
    composer_cfg = ComposerConfig(
        preset=getattr(args, "preset", "auto"),
        temperature=float(getattr(args, "temperature", 1.0)),
        novelty=float(getattr(args, "novelty", 0.5)),
        layers=int(getattr(args, "layers", 6)),
        phrase_bars=int(getattr(args, "phrase_bars", 4)),
        drafts=int(getattr(args, "drafts", 4)),
        humanize=float(getattr(args, "humanize", 0.6)),
        map_path=bool(getattr(args, "use_map", False)),
    )
    score, _ = decode_path_to_score(
        plan_result.path,
        decode_config=decode_config,
        vocabularies=plan_result.vocabularies,
        edo=args.edo,
        tempo_bpm=args.tempo_bpm,
        key=next_key,
        lead_generator=lead_generator,
        drum_generator=drum_generator,
        sections=plan_result.endpoints.sections,
        scale_pitch_classes=() if experiment_plan is None else experiment_plan.scale_pitch_classes,
        instrument_layers=() if experiment_plan is None else experiment_plan.instrument_layers,
        composer=getattr(args, "composer", "legacy"),
        composer_config=composer_cfg,
        composer_diagnostics=composer_diag,
    )
    last_toff = max((e.toff for e in score.note_events), default=0)
    score_duration_seconds = round((last_toff / 480.0) * (60.0 / args.tempo_bpm), 3)

    structural_stats = _build_structural_diagnostics(
        plan_result.path,
        plan_result.vocabularies,
        edo=args.edo,
        sections=plan_result.endpoints.sections,
    )
    run_config_dump = dataclasses.asdict(run_config)
    if run_config.sections is None:
        run_config_dump.pop("sections", None)
    manifest_config = {
        "run_config": run_config_dump,
        "meter": args.meter,
        "groove_family": args.groove_family,
        "tempo_bpm": args.tempo_bpm,
        "output_dir": args.out,
        "track_instruments": _build_track_instruments(
            args, () if experiment_plan is None else experiment_plan.instrument_layers),
        "prior_type": "null" if isinstance(prior, NullPrior) else "configured",
        "composer": getattr(args, "composer", "legacy"),
        "score_duration_seconds": score_duration_seconds,
        "git_revision": _git_revision(),
        "composer_options": {
            "preset": getattr(args, "preset", "auto"),
            "temperature": getattr(args, "temperature", 1.0),
            "novelty": getattr(args, "novelty", 0.5),
            "layers": getattr(args, "layers", 6),
            "phrase_bars": getattr(args, "phrase_bars", 4),
            "drafts": getattr(args, "drafts", 4),
            "humanize": getattr(args, "humanize", 0.6),
            "use_map": getattr(args, "use_map", False),
        },
    }
    if composer_diag:
        manifest_config["composer_diagnostics"] = composer_diag
    if experiment_plan is not None:
        manifest_config["experimental_long_form"] = {
            "plan": dataclasses.asdict(experiment_plan),
            "motif_schedule": [list(item) for item in motif_trace],
            "realized_harmony": realized_harmony,
        }
    manifest = RunManifest(
        seed=args.seed,
        config_dump=_json_ready(manifest_config),
        structural_stats=structural_stats,
        sb_stats=SBDiagnostics.from_plan(plan_result),
        score_duration_seconds=score_duration_seconds,
        git_revision=_git_revision(),
        composer=getattr(args, "composer", "legacy"),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / f"{manifest.run_id}_score.json"
    midi_path = out_dir / f"{manifest.run_id}.mid"
    manifest_path = out_dir / f"{manifest.run_id}_manifest.json"
    track_instruments = _build_track_instruments(
        args, () if experiment_plan is None else experiment_plan.instrument_layers)

    with score_path.open("w", encoding="utf-8") as f:
        json.dump(score.to_dict(), f, indent=2)

    render_midi(
        score,
        _build_edo(args),
        str(midi_path),
        track_instruments=track_instruments,
    )

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2)

    track_programs = {
        name: (None if cfg.is_drum else cfg.program)
        for name, cfg in track_instruments.items()
    }
    package = write_render_package(
        out_dir,
        score=score,
        midi_path=midi_path,
        manifest=manifest,
        path=plan_result.path,
        vocabularies=plan_result.vocabularies,
        edo=args.edo,
        base_tuning=args.base_tuning,
        pitch_bend_range=args.pitch_bend_range,
        rendering_method=args.rendering_method,
        track_programs=track_programs,
        run_id=manifest.run_id,
    )

    print(f"Generated score JSON: {score_path}")
    print(f"Generated multitrack MIDI: {midi_path}")
    print(f"Generated manifest: {manifest_path}")
    print(f"Generated RenderPackage: {package.root}")

def _load_json_file(path: Path, *, kind: str) -> Any:
    """Load a JSON file, converting missing/malformed files into actionable exits."""
    if not path.exists():
        print(f"Error: Could not find {kind} at {path}")
        sys.exit(1)
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        print(f"Error: {path} is not valid JSON ({exc}).")
        sys.exit(1)
    if not isinstance(data, dict):
        print(f"Error: {path} must contain a JSON object at the top level, got {type(data).__name__}.")
        sys.exit(1)
    return data


def _print_timeline(title: str, events: list) -> None:
    """Print a structural timeline as its labeled segments, not just a count."""
    print(f"\n--- {title} ---")
    if not events:
        print("  (no segments)")
        return
    for event in events:
        start = event.get("start_time")
        end = event.get("end_time")
        label = event.get("label")
        print(f"  {start:>5.1f} -> {end:<5.1f} : {label}")


def handle_inspect(args: argparse.Namespace) -> None:
    """Handles the 'inspect' CLI command."""
    manifest_path = Path(args.file)
    data = _load_json_file(manifest_path, kind="manifest")

    required_keys = ("run_id", "sb_stats", "structure")
    missing = [key for key in required_keys if key not in data]
    if missing:
        print(
            f"Error: {manifest_path} is not a valid run manifest "
            f"(missing field(s): {', '.join(missing)})."
        )
        sys.exit(1)

    print(f"\n=== Inspection Report for Run: {data.get('run_id')} ===")

    # --- SB Math Diagnostics ---
    sb = data.get("sb_stats", {})
    print("\n--- Schrödinger Bridge Health ---")
    status = "Converged" if sb.get("converged") else "FAILED"
    print(f"Status:      {status} (in {sb.get('iterations_run')} iterations)")
    print(f"Max Delta:   {sb.get('final_max_delta')}")
    entropy = sb.get("effective_entropy")
    entropy_display = f"{entropy:.4f}" if isinstance(entropy, (int, float)) else "n/a"
    print(f"Entropy:     {entropy_display} (Lower = More Confident)")
    print(f"Pruned dead: {sb.get('pruned_nodes')} nodes")
    print(f"Layer sizes: {sb.get('layer_sizes')}")

    # --- Structural Timelines ---
    structure = data.get("structure", {})
    _print_timeline("Key Timeline", structure.get("key_timeline", []))
    _print_timeline("Chord Timeline", structure.get("chord_timeline", []))
    _print_timeline("Role Timeline", structure.get("role_timeline", []))
    _print_timeline("Groove Timeline", structure.get("groove_timeline", []))

    print("\n--- Boundaries ---")
    boundaries = structure.get("boundaries", [])
    if boundaries:
        print("  " + ", ".join(f"{beat:.1f}" for beat in boundaries))
    else:
        print("  (none)")

    realized = structure.get("tension_curve", [])
    target = structure.get("target_tension_curve", [])

    print("\n--- Tension Arc (realized) ---")
    for time_val, tension in realized:
        bar = "#" * int(tension * 20)
        print(f"Beat {time_val:04.1f}: {bar} ({tension:.3f})")

    if target:
        print("\n--- Target vs Realized Tension ---")
        target_by_time = {t: v for t, v in target}
        for time_val, r_tension in realized:
            t_tension = target_by_time.get(time_val)
            r_bar = "#" * int(r_tension * 20)
            if t_tension is None:
                print(f"  t={time_val:04.1f}  realized {r_bar:<20} ({r_tension:.3f})  target n/a")
                continue
            t_bar = "*" * int(t_tension * 20)
            delta = r_tension - t_tension
            sign = "+" if delta >= 0 else "-"
            print(
                f"  t={time_val:04.1f}  "
                f"target   {t_bar:<20} ({t_tension:.3f})  |  "
                f"realized {r_bar:<20} ({r_tension:.3f})  "
                f"[{sign}{abs(delta):.3f}]"
            )

    deviation = structure.get("tension_deviation", {})
    if deviation:
        print("\n--- Tension Deviation Report ---")
        mae = deviation.get("mean_absolute_error")
        max_err = deviation.get("max_absolute_error")
        peak_off = deviation.get("peak_timing_offset")
        shape_corr = deviation.get("shape_correlation")
        print(f"Mean absolute error:  {mae:.4f}" if isinstance(mae, (int, float)) else f"Mean absolute error:  {mae}")
        print(f"Max absolute error:   {max_err:.4f}" if isinstance(max_err, (int, float)) else f"Max absolute error:   {max_err}")
        print(f"Target peak time:     {deviation.get('target_peak_time')}")
        print(f"Realized peak time:   {deviation.get('realized_peak_time')}")
        print(
            f"Peak timing offset:   {peak_off:+.2f} beats (realized - target)"
            if isinstance(peak_off, (int, float))
            else f"Peak timing offset:   {peak_off}"
        )
        print(
            f"Shape correlation:    {shape_corr:.4f} (Pearson, -1..1)"
            if isinstance(shape_corr, (int, float))
            else f"Shape correlation:    {shape_corr}"
        )
        section_errors = deviation.get("section_errors", {})
        if section_errors:
            print("Section-level MAE:")
            for name, err in section_errors.items():
                print(f"  {name}: {err:.4f}" if isinstance(err, (int, float)) else f"  {name}: {err}")

    print("=========================================================\n")


def handle_export(args: argparse.Namespace) -> None:
    """Handle the export command by rendering a serialized Score to MIDI."""
    score_path = Path(args.file)
    data = _load_json_file(score_path, kind="score file")

    try:
        score = Score.from_dict(data)
    except ScoreValidationError as exc:
        print(f"Error: {score_path} is not a valid score file ({exc}).")
        sys.exit(1)

    edo = _build_edo(args)
    output_path = Path(args.out) if args.out else score_path.with_suffix(".mid")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(
        score,
        edo,
        str(output_path),
        track_instruments=_build_track_instruments(args),
    )
    print(f"Exported multitrack MIDI to: {output_path}")


def handle_render_audio(args: argparse.Namespace) -> None:
    """Validate (or eventually render) a RenderPackage directory."""
    package_root = Path(args.package)
    if not package_root.is_dir():
        print(f"Error: RenderPackage directory not found: {package_root}", file=sys.stderr)
        sys.exit(1)
    try:
        entry = importlib.import_module("aimusic.audio.entry")
    except ImportError:
        print(
            "Error: render-audio requires optional audio dependencies.\n"
            "Install with: pip install -e '.[audio]'",
            file=sys.stderr,
        )
        sys.exit(1)
    profile = Path(args.profile) if args.profile else None
    exit_code = entry.render_audio(
        package_root,
        profile=profile,
        validate_only=args.validate_only,
    )
    sys.exit(exit_code)


def main() -> None:
    parser = argparse.ArgumentParser(description="GTTM + SB Symbolic Music Generator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate", help="Generate a new score")
    gen_parser.add_argument("--seed", type=int, default=None)
    gen_parser.add_argument("--composer", choices=("legacy", "layered"), default="layered")
    gen_parser.add_argument("--preset", choices=("rock", "chamber", "electronic", "jazz", "auto"), default="auto")
    gen_parser.add_argument("--temperature", type=float, default=1.0)
    gen_parser.add_argument("--novelty", type=float, default=0.5)
    gen_parser.add_argument("--layers", type=int, default=6)
    gen_parser.add_argument("--phrase-bars", type=int, choices=(2, 4), default=4)
    gen_parser.add_argument("--drafts", type=int, default=4)
    gen_parser.add_argument("--humanize", type=float, default=0.6)
    gen_parser.add_argument("--map", dest="use_map", action="store_true", default=False)
    gen_parser.add_argument("--beats", type=int, help="Explicit song length in beats; overrides --duration-minutes.")
    gen_parser.add_argument("--duration-minutes", type=float, default=5.0, help="Target song duration when --beats is omitted (default: 5 minutes).")
    gen_parser.add_argument("--sections", nargs="+", help="Optional section-role template; repeats and adapts to the requested length.")
    gen_parser.add_argument("--max-horizon-per-solve", type=int, help="Maximum beat transitions in any one graph/SB solve.")
    gen_parser.add_argument("--experimental-plan-file", help="Opt-in JSON harmony and motif plan; activates section-wise SB bridges.")
    gen_parser.add_argument("--rolling-strength", type=float, help="Override the plan's section-aware roll probability, 0..1.")
    gen_parser.add_argument("--scale-mode", choices=("auto", "none", "major", "natural_minor", "dorian", "mixolydian"), default="auto")
    gen_parser.add_argument("--progression-template", choices=("auto", "none", "I-V-vi-IV", "I-vi-IV-V", "vi-IV-I-V", "ii-V-I"), default="auto")
    gen_parser.add_argument("--orchestration", choices=("auto", "off", "strings", "brass", "ensemble"), default="auto")
    gen_parser.add_argument("--edo", type=int, default=12)
    gen_parser.add_argument("--meter", choices=DEFAULT_METER_SIGNATURES, default="4/4")
    gen_parser.add_argument("--groove-family", choices=DEFAULT_GROOVE_FAMILIES, default="straight")
    gen_parser.add_argument("--tempo-bpm", type=float, default=120.0)
    gen_parser.add_argument("--sample-path", action="store_true")
    gen_parser.add_argument("--subbeats-per-beat", type=int, default=4)
    gen_parser.add_argument("--drum-density", type=float, default=0.75)
    gen_parser.add_argument("--bass-density", type=float, default=0.60)
    gen_parser.add_argument("--comping-density", type=float, default=0.55)
    gen_parser.add_argument("--lead-density", type=float, default=0.45)
    gen_parser.add_argument("--base-tuning", type=int, default=0)
    gen_parser.add_argument("--pitch-bend-range", type=int, default=2)
    gen_parser.add_argument(
        "--rendering-method",
        choices=[method.name for method in MicrotonalRendering],
        default=MicrotonalRendering.MPE.name,
    )
    gen_parser.add_argument(
        "--track-program",
        action="append",
        type=_parse_track_program,
        default=[],
        help="Override a symbolic track's GM program using track=program; repeatable.",
    )
    gen_parser.add_argument(
        "--drum-track",
        action="append",
        default=[],
        help="Treat the named symbolic track as percussion; repeatable.",
    )
    gen_parser.add_argument("--out", type=str, default="./outputs")
    gen_parser.add_argument(
        "--prior-bundle",
        type=str,
        default=None,
        help="Path to a trained prior artifact bundle (requires optional [ml] extra).",
    )
    gen_parser.set_defaults(func=handle_generate)

    ins_parser = subparsers.add_parser("inspect", help="Inspect diagnostics")
    ins_parser.add_argument("file", type=str)
    ins_parser.set_defaults(func=handle_inspect)

    
    exp_parser = subparsers.add_parser("export", help="Export a generated score to MIDI")
    exp_parser.add_argument("file", type=str, help="Path to the score data")
    exp_parser.add_argument("--out", type=str, default=None, help="Output MIDI path")
    exp_parser.add_argument("--edo", type=int, default=12, help="EDO division for rendering")
    exp_parser.add_argument(
        "--base-tuning",
        type=int,
        default=0,
        help="Base MIDI note used by the EDO converter",
    )
    exp_parser.add_argument(
        "--pitch-bend-range",
        type=int,
        default=2,
        help="Pitch-bend range in semitones for MPE rendering",
    )
    exp_parser.add_argument(
        "--rendering-method",
        choices=[method.name for method in MicrotonalRendering],
        default=MicrotonalRendering.MPE.name,
        help="Microtonal MIDI rendering method",
    )
    exp_parser.add_argument(
        "--track-program",
        action="append",
        type=_parse_track_program,
        default=[],
        help="Override a symbolic track's GM program using track=program; repeatable.",
    )
    exp_parser.add_argument(
        "--drum-track",
        action="append",
        default=[],
        help="Treat the named symbolic track as percussion; repeatable.",
    )
    exp_parser.set_defaults(func=handle_export)

    render_parser = subparsers.add_parser(
        "render-audio",
        help="Validate or render audio from a RenderPackage directory",
    )
    render_parser.add_argument(
        "package",
        type=str,
        help="Path to run_<hash>/ RenderPackage directory",
    )
    render_parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Audio config YAML (default: config/audio.default.yaml)",
    )
    render_parser.add_argument(
        "--validate-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Validate RenderPackage only (default). Use --no-validate-only to attempt full render.",
    )
    render_parser.set_defaults(func=handle_render_audio)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
