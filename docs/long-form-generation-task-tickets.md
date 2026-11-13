# Long Form Music Generation Task Tickets
Seven scoped work items for improving naturalness, variety, and runtime
**Purpose.**This backlog turns the current local prototype into seven reviewable Linear tickets. Each ticket names the issue, implementation boundary, expected outcome, and acceptance checks so teammates can take work independently.
**Prototype status.**The branch already contains duration-based form planning, bounded section solves, section tension arcs, automatic scale and chord-plan choices, motif returns, rolling drum fills, strings or brass layers, per-track tension envelopes, and a drum silence safeguard. These are prototype changes and still need an end-to-end generated-MIDI and listening pass. The CLI attempt reported a missing mido dependency, so it did not produce a new file. Groove family is still selected once per run, the lead pitch choices remain narrow, and planning time has not been benchmarked.
**Recommended order.**REQ-01 establishes timing evidence. REQ-02 stabilizes the form and control interface. REQ-03 through REQ-06 can then be split across teammates; REQ-07 integrates listening and objective evaluation across their results.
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
**Problem**Five-minute runs build and solve many local graphs. The current source has likely repeated work in chord proposal scoring and detailed per-edge diagnostics, but no stage timings yet prove which cost dominates.
**Requirements**
- Add reproducible timings for form/boundary planning, candidate generation, graph scoring/building, endpoint resolution, SB iterations, decoding, and MIDI rendering.
- Inspect the HarmonyPrior chord-proposal path: it can score the full chord vocabulary repeatedly even when a section already has a bounded chord pool. Add a plan-aware fast path or cache that preserves legal support and seeded behavior.
- Add a scalar transition-weight path for graph construction so it does not allocate full diagnostic breakdown maps for every candidate; keep full diagnostics available for inspection.
- Benchmark fixed seeds and configs at short and five-minute lengths. Do not lower proposal budgets, graph width, or solver tolerance without a quality and feasibility comparison.
**Required outcome**A stage-level baseline and a measured runtime improvement at unchanged musical settings, with graph support, endpoint feasibility, and reproducibility preserved.
**Acceptance criteria**
- The benchmark reports per-stage time, section count, proposals, retained states/edges, and SB iterations.
- The optimized run is compared with the baseline on the same machine, seed, meter, EDO, and duration; runtime and quality-related diagnostics are summarized together.
- At least three repeated runs are used for the reported median; no speed claim relies on one run.
**Dependencies**Start first; REQ-07 consumes its timing and diagnostic outputs.
# REQ-02  Stabilize form and track trajectory plans
**Problem**The prototype has role-based sections and separate tension envelopes, but the intended intro, development, peak, return, and outro shape needs calibrated validation. All tracks must receive their own planned activity curve without restarting decoder memory at each section.
**Requirements**
- Define the section-role transitions and bar allocation for short and long durations, including a clear lower-energy opening, development, peak region, and release/outro when the horizon permits.
- Keep per-track envelopes for drums, bass, comping, lead, strings, and brass in the plan. Specify how normalized curves combine with the global section tension and realized BeatState tension.
- Interpolate per-track targets at beat resolution and pass them through BeatWindow into decoders; keep one stitched-path decode so voice and rhythm memory remains continuous.
- Support authored plans that omit per-track curves by deriving sensible defaults from their section role and global tension arc.
**Required outcome**A stable, seed-reproducible planning contract that gives each track a distinct section trajectory and preserves it through bounded section splitting.
**Acceptance criteria**
- For a long automatic plan, the manifest shows sections covering the full duration with no gaps or overlaps and includes distinct track envelopes.
- At least one development/peak region and one release section are present when duration allows; short durations degrade gracefully.
- Decoder state continuity is preserved across every stitched boundary; repeated identical seeds replay the same plan.
**Dependencies**Builds on the existing LongFormPlan and PlanningSection prototype; foundational for REQ-03 through REQ-06.
# REQ-03  Develop groove and drum patterns by section
**Problem**Drum velocity and activity now respond to tension, and a fallback hit limits extended drum silence. However, CLI/UI still select one groove family for the entire run, so the rhythm can keep a uniform feel across sections.
**Requirements**
- Add a section-level groove preference or family set and feed it into BeatState groove candidate scoring before the SB solve; retain transition legality and boundary rules.
- Make drum density, subdivision count, kick/snare/hat role, syncopation, and fills respond to the drum trajectory. Keep ordinary rests but prevent unintended multi-beat ensemble holes.
- Let bass and comping react to the selected groove and section phase so rhythmic changes remain coordinated across tracks.
- Preserve the existing explicit fixed-groove option; add an automatic section-varying mode for experiments.
**Required outcome**Section-aware rhythm that can move from sparse to active and back, with groove changes represented in the planned BeatState path rather than patched onto rendered MIDI.
**Acceptance criteria**
- In automatic mode, at least two groove families appear in a suitable long run when the section plan calls for contrast; fixed mode stays fixed.
- Drum activity rises and falls with its envelope, fills align with meter and phrase boundaries, and the configured silence safeguard is measurable.
- Setting drum density to zero still disables drum output; no hard constraint forces notes through an intentional rest section.
**Dependencies**Depends on REQ-02. Uses existing BeatState.groove_id and decoder rhythmic profiles.
# REQ-04  Expand melody pitch and phrase choices
**Problem**The lead register spans multiple octaves, but the decoder often emits one pitch per beat from a narrow chord/head choice. Scale snapping can make successive songs sound constrained even when the key and chord plan differ.
**Requirements**
- Build a phrase-level pitch candidate set from current chord tones, scale tones, approach/neighbor tones, and register goals; favor chord tones at strong beats and permit passing motion at weak beats.
- Use contour, previous pitch, phrase position, tension, and motif identity to score candidates. Keep leap and register costs soft enough to allow meaningful development.
- Give motif returns controlled variation in rhythm, interval, octave, or ornament while keeping recognizable contour anchors.
- Keep 12-EDO and 19-EDO behavior explicit and avoid using a 12-tone-only pitch-class assumption in the decoder.
**Required outcome**Longer, phrase-shaped lead lines with a wider useful pitch palette that remain harmonically grounded and vary across sections and seeds.
**Acceptance criteria**
- Lead diagnostics report pitch range, distinct pitch classes, interval distribution, phrase rest rate, and chord-tone rate.
- Weak-beat passing notes are allowed while strong-beat notes retain a higher chord-tone share.
- Motif returns remain recognizable but are not exact note-for-note copies; output replays with the same seed.
**Dependencies**Depends on REQ-02 trajectory inputs; complements the current scale and motif prototype.
# REQ-05  Plan multi-bar harmony with natural variation
**Problem**The prototype has scale-derived chord pools and soft progression templates, but a short template preference can still create predictable loops or weak phrase-level cadences over a long duration.
**Requirements**
- Extend HarmonyPrior context across chord slots or phrases so candidate scores consider multi-bar motion, section role, cadence distance, and the previous realized progression.
- Combine progression templates as soft references with voice-leading/basic-space costs and section-specific candidate pools; allow controlled substitutions and deviations.
- Vary harmonic rhythm by section tension and meter instead of applying one rate throughout a song.
- Keep the chord prior soft enough that endpoint feasibility and the existing SB bridge support remain valid.
**Required outcome**A harmonic path with readable phrase function, smoother voice leading, and seed-level variation rather than repeated template cycles.
**Acceptance criteria**
- Diagnostics include realized chord sequences, chord-change rates, repeated n-grams, cadence locations, and voice-leading distance.
- Long runs show section-level harmonic contrast while returns can recover earlier material without exact full-song repetition.
- Bridge feasibility and legal transitions remain intact across supported meters and 12/19-EDO vocabularies.
**Dependencies**Depends on REQ-02; shares harmony diagnostics with REQ-07.
# REQ-06  Make orchestration follow the arrangement
**Problem**Strings and brass can currently be added from section/tension thresholds, but a single added layer does not yet provide a full orchestration plan with register, voicing, entry/exit, and role changes across the song.
**Requirements**
- Represent optional instrument roles in the plan with section activation, dynamic target, register, voicing density, and musical function such as sustain, accent, counterline, or transition fill.
- Generate each layer through the symbolic decoder from BeatState, harmony, section goals, and its own decoder memory; do not add notes after MIDI rendering.
- Resolve per-track General MIDI programs through the existing track-instrument configuration and serialize realized layer decisions in the manifest.
- Prevent doubled registers and excessive simultaneous chord tones; make optional layers respond to the same form while retaining independent trajectories.
**Required outcome**A coordinated texture that can add or remove a layer at meaningful points and supports the peak without making every section uniformly dense.
**Acceptance criteria**
- Each enabled layer has a documented program, active sections, role, and register in the plan/manifest.
- Layer notes agree with realized harmony and section activity; disabling orchestration leaves the four core tracks unchanged for the same plan and seed.
- Renderer creates separate score/MIDI tracks with correct instrument assignments.
**Dependencies**Depends on REQ-02 and the harmonic outputs of REQ-05; builds on the current strings/brass prototype.
# REQ-07  Evaluate long-form musical quality and regressions
**Problem**The prototype has not yet been evaluated from fresh long-form outputs. Runtime, full-mix silence, pitch variety, harmonic repetition, and section contrast need consistent evidence before claiming improvements.
**Requirements**
- Add a reproducible multi-seed generation matrix covering short and five-minute runs, supported meters, 12/19-EDO, fixed/automatic groove, scale modes, progression settings, and orchestration off/on.
- Compute diagnostics for runtime by stage, actual duration, section balance, per-track event density/velocity, longest all-track silence, drum gaps, melodic range/entropy, chord repetition, groove transitions, and instrument entrances.
- Create a listening review sheet that records naturalness, phrase continuity, groove, tension/release, repetition, and ending quality against the baseline.
- Set agreed scorer floors and regression thresholds; keep human listening for qualities not captured by symbolic metrics.
**Required outcome**A repeatable evidence package that identifies regressions and lets the team decide which variants sound more natural across seeds.
**Acceptance criteria**
- A single documented command or script generates the matrix and saves MIDI, manifests, metric summaries, and runtime logs.
- Metrics are section- and track-aware and compared against the current prototype baseline.
- Quality claims are reported only when metric floors and listening evidence support them; failed seeds remain visible in the report.
**Dependencies**Integrates REQ-01 through REQ-06; final evaluation gate before promoting the experiment beyond the local branch.
# Linear ticket fields
For each ticket, create one Linear issue using the REQ title and paste the Problem, Requirements, Required outcome, Acceptance criteria, and Dependencies sections into the corresponding description. Keep the REQ number in the issue title until the team assigns project identifiers.
