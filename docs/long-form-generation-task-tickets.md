# Long Form Music Generation Task Tickets
Seven scoped work items for improving naturalness, variety, and runtime
**Purpose:** This backlog defines seven reviewable Linear tickets based on the current `long-form-generation` branch. Each ticket states what is already prototyped, what remains, and how the team can tell when the work is complete.

**Current prototype:** Duration-based form planning, bounded section solves, section tension arcs, automatic scale and chord-plan choices, motif returns, and rolling fills are implemented. The decoder now gives active drums a beat-level pulse with meter-aware kick/snare accents, separates track activation draws, and anchors bass at bar starts, chord changes, and phrase boundaries. Automatic orchestration plans sustained strings and peak-section brass accents. These changes have passed syntax and whitespace checks, but a fresh generated MIDI has not yet been listened to. Groove family is still selected once per run, lead pitch/phrase choices remain narrow, and planning time has not been benchmarked.

**Recommended order:** REQ-01 establishes timing evidence. REQ-02 validates the form and trajectory contract. REQ-03 through REQ-06 refine separate musical layers. REQ-07 compares generated MIDI against the previous baseline using measurements and listening notes.
| Ticket | Outcome |
| --- | --- |
| REQ-01  Planning runtime | Measure and reduce long-form generation time without shrinking search blindly. |
| REQ-02  Form and trajectory contract | Give each section and track an explicit, continuous role in the song arc. |
| REQ-03  Groove and drum development | Let rhythmic feel evolve by section and prevent unintended long mute gaps. |
| REQ-04  Melody and motif vocabulary | Expand pitch and phrase choices while retaining tonal fit and motif identity. |
| REQ-05  Multi-bar harmony | Improve progression variety, harmonic rhythm, voice leading, and cadences. |
| REQ-06  Dynamic orchestration | Make added instruments respond musically to form, tension, and track roles. |
| REQ-07  Long-form evaluation | Compare seeds with reproducible structural, runtime, and listening evidence. |

# REQ-01  Profile and accelerate planning
**Problem:** Five-minute runs build and solve many local graphs, but there are no stage timings to show whether candidate generation, graph construction, endpoint resolution, Schrödinger Bridge iterations, decoding, or rendering dominates runtime. Optimization based on assumptions could reduce musical search quality without fixing the slow stage.
**Requirements:**
- Add reproducible timings for form/boundary planning, candidate generation, graph scoring/building, endpoint resolution, SB iterations, decoding, and MIDI rendering.
- Profile the current HarmonyPrior and sparse-graph paths before changing them. Optimize only measured repeated work, such as equivalent candidate validation or score computation, while preserving legal support and seeded behavior.
- Keep diagnostic detail optional in the hot path if profiling shows it contributes materially to runtime; retain full diagnostics for inspection.
- Benchmark fixed seeds and configs at short and five-minute lengths. Do not lower proposal budgets, graph width, or solver tolerance without a quality and feasibility comparison.
**Required outcome:** A stage-level baseline and a measured runtime improvement at unchanged musical settings, with graph support, endpoint feasibility, and reproducibility preserved.
**Acceptance criteria:**
- The benchmark reports per-stage time, section count, proposals, retained states/edges, and SB iterations.
- The optimized run is compared with the baseline on the same machine, seed, meter, EDO, and duration; runtime and quality-related diagnostics are summarized together.
- At least three repeated runs are used for the reported median; no speed claim relies on one run.
**Dependencies:** Start first; REQ-07 consumes its timing and diagnostic outputs.
# REQ-02  Stabilize form and track trajectory plans
**Problem:** The prototype now plans bounded sections and per-track tension envelopes. Their musical calibration and behavior across different durations and meters still need validation, including continuity at stitched section boundaries.
**Current implementation:** Per-track arcs are interpolated into `BeatWindow`; the path is stitched and decoded once, preserving each decoder's state across boundaries.
**Requirements:**
- Define the section-role transitions and bar allocation for short and long durations, including a clear lower-energy opening, development, peak region, and release/outro when the horizon permits.
- Keep per-track envelopes for drums, bass, comping, lead, strings, and brass in the plan. Specify how normalized curves combine with the global section tension and realized BeatState tension.
- Interpolate per-track targets at beat resolution and pass them through BeatWindow into decoders; keep one stitched-path decode so voice and rhythm memory remains continuous.
- Support authored plans that omit per-track curves by deriving sensible defaults from their section role and global tension arc.
**Required outcome:** A stable, seed-reproducible planning contract that gives each track a distinct section trajectory and preserves it through bounded section splitting.
**Acceptance criteria:**
- For a long automatic plan, the manifest shows sections covering the full duration with no gaps or overlaps and includes distinct track envelopes.
- At least one development/peak region and one release section are present when duration allows; short durations degrade gracefully.
- Decoder state continuity is preserved across every stitched boundary; repeated identical seeds replay the same plan.
**Dependencies:** Builds on the existing LongFormPlan and PlanningSection prototype; foundational for REQ-03 through REQ-06.
# REQ-03  Develop groove and drum patterns by section
**Problem:** The prototype now prevents long drum dropouts with a beat-level pulse and meter-aware kick/snare anchors, and separates drum activation from bass activation. Groove family is still selected once per run, and the new pattern has not yet been checked in a freshly generated MIDI for feel, density, or meter-specific edge cases.
**Current implementation:** Drum density zero still mutes the track. At positive density, the decoder keeps a basic pulse and uses density, tension, groove offsets, and seeded activation for additional hits. Bass has bar-start, chord-change, and phrase-boundary anchors.
**Requirements:**
- Plan section-specific groove preferences before the Schrödinger Bridge solve, while retaining the current fixed-groove option.
- Refine subdivision, kick/snare/hat balance, syncopation, and fills by meter and section trajectory. Keep intentional rests while measuring unintended all-track gaps.
- Let bass and comping respond to the selected groove and section phase so rhythmic changes coordinate across tracks.
**Required outcome:** Section-aware rhythm that can move from sparse to active and back, with groove changes represented in the planned BeatState path rather than patched onto rendered MIDI.
**Acceptance criteria:**
- For positive drum density, the baseline pulse and meter accents appear across the active section; density zero produces no drum events.
- In automatic section-aware mode, contrasting sections can select different groove families before decoding; fixed mode remains fixed.
- Metrics report drum event gaps and longest all-track silence by section. Fills align to meter/phrase boundaries, while the track's activity and velocity follow its planned tension arc.
**Dependencies:** Depends on REQ-02. Uses existing BeatState.groove_id and decoder rhythmic profiles.
# REQ-04  Expand melody pitch and phrase choices
**Problem:** The prototype supports scale-constrained notes and generated motif returns, but the lead still emits one note per beat and does not plan a broad phrase-level set of chord, scale, approach, and neighbor tones. The result can sound constrained even when the key and chord plan differ.
**Current implementation:** Automatic plans choose a scale and motif; the lead decoder follows the motif and section plan, while pitch choices remain limited compared with a phrase-aware candidate planner.
**Requirements:**
- Build a phrase-level pitch candidate set from current chord tones, scale tones, approach/neighbor tones, and register goals; favor chord tones at strong beats and permit passing motion at weak beats.
- Use contour, previous pitch, phrase position, tension, and motif identity to score candidates. Keep leap and register costs soft enough to allow meaningful development.
- Give motif returns controlled variation in rhythm, interval, octave, or ornament while keeping recognizable contour anchors.
- Keep 12-EDO and 19-EDO behavior explicit and avoid using a 12-tone-only pitch-class assumption in the decoder.
**Required outcome:** Longer, phrase-shaped lead lines with a wider useful pitch palette that remain harmonically grounded and vary across sections and seeds.
**Acceptance criteria:**
- Lead diagnostics report pitch range, distinct pitch classes, interval distribution, phrase rest rate, and chord-tone rate.
- Weak-beat passing notes are allowed while strong-beat notes retain a higher chord-tone share.
- Motif returns remain recognizable but are not exact note-for-note copies; output replays with the same seed.
**Dependencies:** Depends on REQ-02 trajectory inputs; complements the current scale and motif prototype.
# REQ-05  Plan multi-bar harmony with natural variation
**Problem:** The prototype has scale-derived chord pools and soft progression templates, but a short template preference can still create predictable loops or weak phrase-level cadences over a long duration.
**Requirements:**
- Extend HarmonyPrior context across chord slots or phrases so candidate scores consider multi-bar motion, section role, cadence distance, and the previous realized progression.
- Combine progression templates as soft references with voice-leading/basic-space costs and section-specific candidate pools; allow controlled substitutions and deviations.
- Vary harmonic rhythm by section tension and meter instead of applying one rate throughout a song.
- Keep the chord prior soft enough that endpoint feasibility and the existing SB bridge support remain valid.
**Required outcome:** A harmonic path with readable phrase function, smoother voice leading, and seed-level variation rather than repeated template cycles.
**Acceptance criteria:**
- Diagnostics include realized chord sequences, chord-change rates, repeated n-grams, cadence locations, and voice-leading distance.
- Long runs show section-level harmonic contrast while returns can recover earlier material without exact full-song repetition.
- Bridge feasibility and legal transitions remain intact across supported meters and 12/19-EDO vocabularies.
**Dependencies:** Depends on REQ-02; shares harmony diagnostics with REQ-07.
# REQ-06  Make orchestration follow the arrangement
**Problem:** Automatic orchestration now combines a sustained strings layer with brass accents in higher-energy sections. These prototype parts use simple chord voicings and threshold-based activation; their sound, balance, voice leading, and section transitions have not yet been validated by listening.
**Current implementation:** Each planned layer is emitted in the symbolic decoder from the realized chord and section tension. Strings sustain through a chord or section span; brass accents stronger beats and phrase boundaries. CLI/UI also allow strings, brass, ensemble, or off.
**Requirements:**
- Refine plan-level instrument roles with section activation, dynamic target, register, voicing density, and functions such as sustain, accent, counterline, or transition fill.
- Generate each layer through the symbolic decoder from BeatState, harmony, section goals, and its own decoder memory; do not add notes after MIDI rendering.
- Resolve per-track General MIDI programs through the existing track-instrument configuration and serialize realized layer decisions in the manifest.
- Prevent doubled registers and excessive simultaneous chord tones; make optional layers respond to the same form while retaining independent trajectories.
**Required outcome:** A coordinated texture that can add or remove a layer at meaningful points and supports the peak without making every section uniformly dense.
**Acceptance criteria:**
- Auto mode produces the planned strings/brass combination in appropriate sections; explicit strings, brass, ensemble, and off selections behave as documented.
- Each enabled layer has a documented program, active sections, role, and register in the plan/manifest; velocities and entries follow the section trajectory.
- Layer notes agree with realized harmony and section activity; disabling orchestration leaves the four core tracks unchanged for the same plan and seed.
- Renderer creates separate score/MIDI tracks with correct instrument assignments.
**Dependencies:** Depends on REQ-02 and the harmonic outputs of REQ-05; builds on the current strings/brass prototype.
# REQ-07  Evaluate long-form musical quality and regressions
**Problem:** The latest rhythm and orchestration changes have not yet been evaluated on fresh generated MIDI. Runtime, full-mix gaps, track balance, melodic variety, harmonic repetition, and section contrast need comparable evidence before the prototype's quality can be assessed.
**Requirements:**
- Add a reproducible multi-seed generation matrix covering short and five-minute runs, supported meters, 12/19-EDO, fixed/automatic groove, scale modes, progression settings, and orchestration off/on.
- Compute diagnostics for runtime by stage, actual duration, section balance, per-track event density/velocity, longest all-track silence, drum gaps, melodic range/entropy, chord repetition, groove transitions, and instrument entrances.
- Create a listening review sheet that records naturalness, phrase continuity, groove, tension/release, repetition, and ending quality against the baseline.
- Set agreed scorer floors and regression thresholds; keep human listening for qualities not captured by symbolic metrics.
**Required outcome:** A repeatable evidence package that identifies regressions and lets the team decide which variants sound more natural across seeds.
**Acceptance criteria:**
- A single documented command or script generates the matrix and saves MIDI, manifests, metric summaries, and runtime logs.
- Metrics are section- and track-aware and compared against the current prototype baseline.
- Quality claims are reported only when metric floors and listening evidence support them; failed seeds remain visible in the report.
**Dependencies:** Integrates REQ-01 through REQ-06; final evaluation gate before promoting the experiment beyond the local branch.
# Linear ticket fields
For each ticket, create one Linear issue using the REQ title and paste the Problem, Requirements, Required outcome, Acceptance criteria, and Dependencies sections into the corresponding description. Keep the REQ number in the issue title until the team assigns project identifiers.
