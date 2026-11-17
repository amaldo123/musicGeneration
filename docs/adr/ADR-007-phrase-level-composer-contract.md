# ADR-007: Phrase-Level Composer Decoder Contract

## Status
Accepted

## Date
2026-11-17

## Context
ADR-006 established pure per-beat track generators (`gen_bass`, `gen_comping`, `gen_lead`, `gen_drums`) operating over individual `BeatWindow` contexts. While mathematically pure and modular, single-beat generation makes musical phrasing, harmonic voice-leading arcs, polymetric groove cells, and long-range motif development difficult to coordinate across tracks without introducing hidden mutable memory or breaking independence.

Furthermore, dynamic orchestration in the legacy loop relied on local hysteresis flags across loop iterations rather than first-class stateful engines, making pad sustain and brass accent behaviors hard to test, extend, or configure.

A phrase-level composer decoder is required that produces rich multi-instrument scores with overlapping rhythmic layers, stochastic seeded choices, and human-composer-like arrangement, while honoring the strict purity and independence principles of ADR-006.

## Decision
1. **Phrase-Granularity Contract:**
   - Introduce `PhraseWindow`, `PhraseStepResult`, `PhraseGenerator` (Protocol), and `_run_track_phrases` as the phrase-granularity analogue of ADR-006's per-beat contract.
   - The legacy per-beat contract and all existing `gen_*` / `generate_*_events` signatures remain completely unchanged and opt-in via `decode_path_to_score(..., composer="legacy")`.
   - The composer decoder is available as `composer="layered"`.

2. **Immutable Pre-Computed Plan for Cross-Track Coordination:**
   - Cross-track dependencies (kick pattern, lead rhythm skeleton for counter-melody hocketing, texture roles, motif definitions) are computed up front from the lead sheet into an immutable `ComposerPlan`.
   - Engines never read another engine's output or state. Every engine is an independent, pure function of `(phrase_window, plan_slice, *, state, key, cfg, vocabularies, edo, ticks_per_beat)`. Engines are strictly order-independent.

3. **Explicit Frozen Dataclass States:**
   - Each track engine maintains one small frozen dataclass state (`BassState`, `VoicingState`, `MelodyState`, `CounterState`, `DrumPhraseState`, `PadState`).
   - Motif definitions live in the immutable plan; only the active motif position and contour are tracked in the engine's state.
   - No shared mutable memory blob, no closures holding state.

4. **Dedicated Orchestration Engines:**
   - Layered mode replaces the legacy local hysteresis flags with proper, dedicated `pad` and `brass` engines with explicit states, maintaining harmonic cohesion with comping voicings while controlling density and phrase-boundary accents.

5. **EDO-Generic Pitch Math & Determinism:**
   - Scale-degree pitch calculations operate in scale-degree indices and pitch classes mod `edo`, mapping to MIDI notes via `_nearest_pitch` and `_fit_pitch_to_register`.
   - Deterministic execution: identical seed and configuration yield identical scores (tick-exact when `humanize=0`).

## Alternatives Considered
- **Shared `ComposerMemory` Blob:** Passing a mutable or shared blackboard between engines across turns. *Rejected* because it couples track generation order, destroys pure functional testing, and creates non-reproducible race conditions.
- **Engines Reading Other Engines' Events:** Having downstream engines (e.g. bass, counter-melody) inspect the output of upstream engines (drums, lead). *Rejected* because it forces a strict sequential execution order and prevents parallelization or out-of-order phrase generation.
