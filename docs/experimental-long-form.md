# Long-form generation experiment

This opt-in prototype builds on `codex/req2` section-wise Method A. Each
section receives its own sparse transition graph and Schrödinger Bridge solve.
Neighboring solves share the same multi-state boundary distribution. Sampling
passes the selected boundary state forward; MAP uses a single Viterbi pass over
the solved section kernels. The resulting stitched BeatState path is decoded
once, so bass, comping, drums, and lead decoder memory stay continuous.

## New plans

Without a plan file, the seed now generates a variable-length section form,
tension arcs, a tonal mode, chord candidate pools and change rates, and a motif
contour. Section roles follow seeded weighted transitions; bar allocation is
seed-jittered and each solve is bounded to at most 32 beats by default. A plan file is an optional authored
override. CLI generation defaults to five minutes; the UI targets five minutes
when its beat override is blank. The beat count rounds up to a full bar at the
selected tempo and meter. `--beats` or the UI beat override sets an explicit
length instead. Authored section bar counts are treated as proportions and
rescaled to fit the requested length, split into bounded solver sections while
retaining each authored section's role, harmony candidates, motif entries, and
roll settings. `--max-horizon-per-solve` can request an even smaller bound.

Each section's chord list is a candidate pool, not a preselected progression.
At each transition, the harmonic log-prior evaluates candidates against the
previous chord, current section tension, cadence proximity, and section-specific
chord-change rate. It favors smooth Lerdahl basic-space motion while permitting
wider moves at higher tension and returning to a stable anchor near cadences.
The bridge sampler chooses the path; the manifest records the chords that were
actually generated. Authored `"mode": "fixed"` retains its fixed-plan meaning
as candidate behavior for compatibility, while automatic plans always use the
state-conditioned mode.

Automatic plans choose a tonic and scale mode from the run seed. The selected
scale builds the diatonic chord pool and reaches the lead decoder, which maps
melody notes to nearby scale tones. Choose `--scale-mode none` to disable melody
pitch restriction while retaining a major-derived progression map. A selected
progression template adds a soft cyclic chord preference to the same section
harmony prior; it does not replace the graph or prescribe the complete chord
path. Supported templates are `I-V-vi-IV`, `I-vi-IV-V`, `vi-IV-I-V`, and
`ii-V-I`.

`--orchestration` can add a seed-selected strings or brass layer. Its activation
is limited to planned sections and uses hysteresis on a blend of planned section
tension and realized BeatState tension. The decoder emits chord-tone sustains
or strong-beat accents into the symbolic score, and the layer renders as a
normal MIDI track using its planned General MIDI program. Set
`--orchestration off` to compare without the added layer. CLI and UI expose
these controls.

Automatic sections also carry independent tension envelopes for drums, bass,
comping, lead, strings, and brass. The envelopes blend each section's seeded
arc with an intro, theme, development, bridge, return, or outro role profile.
Each decoder interpolates its own envelope across the section and uses it for
activation, velocity, and expression; drums and comping also use it to vary
subdivision density. Track decoder state still runs continuously over the full
stitched path. Authored plans can optionally provide `track_tension_arcs` as a
map from track name to an array of normalized values in each section.

Harmony is applied inside graph scoring. For section `s` and realized chord
slot `j`, the experiment adds `+lambda_h` to an edge arriving at that chord
and `-lambda_h` to alternatives. Thus the local reference kernel is
`K_s(x,y) = exp(log_weight_s(x,y) + H_s(y))`, and the bridge still solves the
same endpoint-constrained Schrödinger system on each bounded section graph.
Shared boundary marginals and the existing soft stitch costs continue to
govern joins; the harmonic prior does not force an infeasible endpoint.

Motifs have a seed-generated random-walk pitch contour, an introduction
section, and return sections. At planned motif beats, a lead-step wrapper emits the contour note
and sets the normal `LeadDecoderState.prev_pitch` to that pitch. The ordinary
lead decoder handles every other beat, so voice-leading memory remains
continuous through the stitched path. A seeded, small contour perturbation is
applied to interior notes on returns. Bass and comping use their normal
whole-path decoders. In configured rolling sections, bar-end snare rolls are
added with probability and velocity scaled by the section tension arc and
realized BeatState tension. More specifically, decoder dynamics blend the
section's interpolated target tension with realized BeatState tension:
`T = 0.5 * T_section + 0.5 * T_state`. That value controls note velocity,
expression, and density activation across the tracks. Roll chance is
`strength * (0.2 + 0.8*T) * (0.2 + 0.8*T_section)` and roll velocity rises with
both values. The BeatState groove family selects straight, syncopated, or
swung roll placement. Set roll strength to zero to disable added fills.

Run the automatic five-minute form with:

```powershell
python -m aimusic.app.cli generate --seed 11 --duration-minutes 5 --meter 4/4 `
  --out ./outputs/long-form-experiment
```

To use the authored example instead, add
`--experimental-plan-file config/experimental-long-form-example.json`.

The CLI reports section build and solve progress, each with its beat horizon.
The manifest records the plan, scheduled motif contour, realized chords, section solve
summaries and joins. Default runs retain their existing manifest schema.
This is an experimental prior/decoder combination; evaluate several seeds,
inspect harmony and section transitions, then render and listen before claiming
musical improvement. The tests cover harmonic potential values and replay,
duration scaling, motif replay determinism, and the section-wise solver
behavior inherited from REQ-02. `ui.py` exposes a plan JSON path, beat-count
scaling, and a rolling-strength control.
