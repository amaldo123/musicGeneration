import unittest

from aimusic.core.core_types import BeatState
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_tonal_context
from aimusic.decode import BeatWindow, _musical_tension
from aimusic.experimental.long_form import (
    HarmonicSection,
    HarmonyPrior,
    LongFormPlan,
    Motif,
    beats_for_duration,
    build_motif_lead_generator,
    generate_automatic_plan,
    motif_schedule,
)
from aimusic.decode import generate_lead_events
from aimusic.planning.plans import PlanningSection
from aimusic.scoring.priors import NullPrior, PriorContext


class LongFormExperimentTests(unittest.TestCase):
    def setUp(self):
        self.plan = LongFormPlan(
            meter="4/4",
            sections=(
                PlanningSection("theme", 0, 4, 2),
                PlanningSection("return", 4, 8, 3),
            ),
            harmony=(HarmonicSection("theme", ("Cmaj", "Fmaj")),),
            motifs=(Motif("hook", (0, 2, 4, 7), ("return",), "theme"),),
            beats_per_chord=2,
        )
        self.vocabs = build_tonal_context(12).vocabularies

    def test_five_minute_default_converts_to_full_bars(self):
        self.assertEqual(beats_for_duration(5, 120, "4/4"), 600)
        self.assertEqual(beats_for_duration(5, 110, "4/4"), 552)

    def test_automatic_form_harmony_and_motif_are_seed_reproducible(self):
        first = generate_automatic_plan(total_beats=64, meter="4/4", seed=11,
                                        vocabularies=self.vocabs)
        replay = generate_automatic_plan(total_beats=64, meter="4/4", seed=11,
                                        vocabularies=self.vocabs)
        self.assertEqual(first, replay)
        self.assertEqual(first.total_beats, 64)
        self.assertTrue(first.harmony)
        self.assertTrue(first.motifs)

    def test_harmony_is_a_log_linear_prior_not_a_path_override(self):
        prior = HarmonyPrior(NullPrior(), self.plan, self.vocabs, key=RNGKey(3))
        target = self.vocabs.chords.token_for_label("Cmaj").id
        other = self.vocabs.chords.token_for_label("Gmaj").id
        context = PriorContext(section_name="theme")
        previous = BeatState(0, 0, 0, 0, target, 0, 0, 0)
        preferred = BeatState(0, 1, 0, 0, target, 0, 0, 0)
        alternate = BeatState(0, 1, 0, 0, other, 0, 0, 0)
        self.assertGreater(prior.logp_next(previous, preferred, 0, context),
                           prior.logp_next(previous, alternate, 0, context))
        replay = HarmonyPrior(NullPrior(), self.plan, self.vocabs, key=RNGKey(3))
        sample_path = (previous, preferred, alternate, alternate, preferred,
                       preferred, previous, previous)
        self.assertEqual(prior.realize_path(sample_path), replay.realize_path(sample_path))
        self.assertEqual(prior.realized_harmony["theme"], ("Cmaj", "Gmaj"))

    def test_requested_length_scales_bar_proportions(self):
        scaled = self.plan.with_total_beats(16)
        self.assertEqual(scaled.total_beats, 16)
        self.assertEqual([(section.end_time - section.start_time) for section in scaled.sections], [8, 8])

    def test_section_tension_arc_changes_decoder_dynamics_input(self):
        chord_id = self.vocabs.chords.token_for_label("Cmaj").id
        state = BeatState(0, 0, 0, 0, chord_id, 0, 0, 0)
        window = BeatWindow(0, 4, None, None, True, False, False, False,
                            section_name="theme", target_tension=0.9)
        self.assertAlmostEqual(_musical_tension(state, window, self.vocabs), 0.55)

    def test_motif_returns_replay_with_seed_and_land_on_declared_sections(self):
        chord_id = self.vocabs.chords.token_for_label("Cmaj").id
        path = tuple(BeatState(0, beat % 4, 0, 0, chord_id, 0, 0, 0) for beat in range(8))
        generator = build_motif_lead_generator(self.plan)
        first, _ = generate_lead_events(path, key=RNGKey(7), vocabularies=self.vocabs,
                                        generator=generator)
        second, _ = generate_lead_events(path, key=RNGKey(7), vocabularies=self.vocabs,
                                         generator=generator)
        self.assertEqual(first, second)
        beats = {item[1] for item in motif_schedule(self.plan)}
        self.assertEqual(beats, set(range(8)))
        self.assertTrue(all(event.ton // 480 in beats for event in first))


if __name__ == "__main__":
    unittest.main()
