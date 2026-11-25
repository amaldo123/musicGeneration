import hashlib
import tempfile
import unittest
from pathlib import Path

from aimusic.arrangement import (
    RHYTHM_PATTERNS,
    apply_arrangement,
    get_active_roles,
    get_node_tension,
    get_section_for_beat,
    get_subbeat_slots,
    pick_rhythm_pattern,
    split_node_into_roles,
)
from aimusic.core.config import DecodeConfig, EDOConfig, MicrotonalRendering, StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_VOCABULARIES
from aimusic.decode import decode_path_to_score
from aimusic.planning.plans import MethodARunConfig, run_method_a
from aimusic.render import render_midi
from aimusic.theory.edo import EDO

VOCABS = DEFAULT_VOCABULARIES


def _sample_node() -> BeatState:
    return BeatState(
        meter_id=0,
        beat_in_bar=0,
        boundary_lvl=0,
        key_id=0,
        chord_id=0,
        role_id=0,
        head_id=0,
        groove_id=0,
    )


class TestArrangementTask1(unittest.TestCase):
    def test_get_subbeat_slots_helper(self) -> None:
        node = _sample_node()
        # 1 sub-slot for quarter notes (today's behavior)
        self.assertEqual(get_subbeat_slots(node, subdivision=1, ticks_per_beat=480), (0,))
        # 2 sub-slots for 8th notes
        self.assertEqual(get_subbeat_slots(node, subdivision=2, ticks_per_beat=480), (0, 240))
        # 4 sub-slots for 16th notes
        self.assertEqual(
            get_subbeat_slots(node, subdivision=4, ticks_per_beat=480),
            (0, 120, 240, 360),
        )
        # With beat_index
        self.assertEqual(
            get_subbeat_slots(node, subdivision=2, ticks_per_beat=480, beat_index=3),
            (1440, 1680),
        )
        # Invalid subdivision
        with self.assertRaises(ValueError):
            get_subbeat_slots(node, subdivision=3)

    def test_flag_off_matches_old_output_byte_identical(self) -> None:
        """With --subdivision 1 (flag off), output must be byte-identical to before."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=4,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        old_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        # Flag off / default: subdivision=1
        new_score = apply_arrangement(
            old_score,
            plan_result.path,
            subdivision=1,
        )

        self.assertEqual(old_score.to_dict(), new_score.to_dict())

        edo = EDO(
            EDOConfig(
                n=12,
                base_tuning=0,
                pitch_bend_range=2,
                microtonal_rendering_method=MicrotonalRendering.MPE,
            )
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            old_midi_path = Path(temp_dir) / "old.mid"
            new_midi_path = Path(temp_dir) / "new.mid"
            render_midi(old_score, edo, str(old_midi_path))
            render_midi(new_score, edo, str(new_midi_path))

            old_bytes = old_midi_path.read_bytes()
            new_bytes = new_midi_path.read_bytes()

            self.assertEqual(
                hashlib.sha256(old_bytes).hexdigest(),
                hashlib.sha256(new_bytes).hexdigest(),
            )

    def test_subdivision_2_and_4_plays_same_notes_at_finer_positions(self) -> None:
        """Subdivision 2 or 4 places the same notes at finer positions."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=4,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        base_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        # Test subdivision=2 (8ths, 240 ticks)
        score_sub2 = apply_arrangement(base_score, plan_result.path, subdivision=2)
        self.assertGreater(len(score_sub2), len(base_score))
        for ev in score_sub2.note_events:
            self.assertEqual(ev.ton % 240, 0)
        # Verify 8th off-beat onsets exist
        offbeats_2 = [ev for ev in score_sub2.note_events if ev.ton % 480 == 240]
        self.assertGreater(len(offbeats_2), 0)

        # Test subdivision=4 (16ths, 120 ticks)
        score_sub4 = apply_arrangement(base_score, plan_result.path, subdivision=4)
        self.assertGreater(len(score_sub4), len(score_sub2))
        for ev in score_sub4.note_events:
            self.assertEqual(ev.ton % 120, 0)
        # Verify 16th off-beat onsets exist
        offbeats_4 = [ev for ev in score_sub4.note_events if ev.ton % 240 == 120]
        self.assertGreater(len(offbeats_4), 0)

        # Verify harmony / pitches: all pitches in subdivided scores come from base_score for each beat
        for b_idx in range(4):
            base_pitches = {
                (ev.track, ev.h)
                for ev in base_score.note_events
                if ev.ton // 480 == b_idx
            }
            sub2_pitches = {
                (ev.track, ev.h)
                for ev in score_sub2.note_events
                if ev.ton // 480 == b_idx
            }
            sub4_pitches = {
                (ev.track, ev.h)
                for ev in score_sub4.note_events
                if ev.ton // 480 == b_idx
            }
            self.assertEqual(base_pitches, sub2_pitches)
            self.assertEqual(base_pitches, sub4_pitches)


class TestArrangementTask2(unittest.TestCase):
    def test_rhythm_pattern_library_structure(self) -> None:
        """Verify rhythm pattern library contents and pattern picking."""
        for sub in (1, 2, 4):
            self.assertIn(sub, RHYTHM_PATTERNS)
            for variety in ("off", "low", "high"):
                self.assertIn(variety, RHYTHM_PATTERNS[sub])
                for pat in RHYTHM_PATTERNS[sub][variety]:
                    self.assertEqual(len(pat), sub)
                    self.assertTrue(all(v in (0, 1) for v in pat))

        # Variety "off" returns uniform pattern
        self.assertEqual(pick_rhythm_pattern(4, variety="off"), [1, 1, 1, 1])
        self.assertEqual(pick_rhythm_pattern(2, variety="off"), [1, 1])

        # Pick with seeded RNG
        key = RNGKey(seed=123)
        pat = pick_rhythm_pattern(4, variety="high", key=key, beat_index=0)
        self.assertEqual(len(pat), 4)

        with self.assertRaises(ValueError):
            pick_rhythm_pattern(4, variety="invalid")

    def test_rhythm_variety_off_matches_old_output_byte_identical(self) -> None:
        """With --rhythm-variety off and --subdivision 1, output is byte-identical."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=4,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        old_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        new_score = apply_arrangement(
            old_score,
            plan_result.path,
            subdivision=1,
            rhythm_variety="off",
            key=next_key,
        )
        self.assertEqual(old_score.to_dict(), new_score.to_dict())

    def test_different_seeds_differ_in_rhythm_keep_same_harmony(self) -> None:
        """Two runs with different seeds differ in rhythm but keep the same harmony."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=8,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        base_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        key1 = RNGKey(seed=101)
        key2 = RNGKey(seed=999)

        score1 = apply_arrangement(
            base_score,
            plan_result.path,
            subdivision=4,
            rhythm_variety="high",
            key=key1,
        )
        score2 = apply_arrangement(
            base_score,
            plan_result.path,
            subdivision=4,
            rhythm_variety="high",
            key=key2,
        )

        # 1. Rhythms differ (different onset distributions / timings)
        onsets1 = tuple(ev.ton for ev in score1.note_events)
        onsets2 = tuple(ev.ton for ev in score2.note_events)
        self.assertNotEqual(onsets1, onsets2)

        # 2. Harmonies are identical (same pitch classes and pitches per beat from the node)
        for b_idx in range(8):
            pitches1 = {
                (ev.track, ev.h)
                for ev in score1.note_events
                if ev.ton // 480 == b_idx
            }
            pitches2 = {
                (ev.track, ev.h)
                for ev in score2.note_events
                if ev.ton // 480 == b_idx
            }
            self.assertEqual(pitches1, pitches2)


class TestArrangementTask3(unittest.TestCase):
    def test_split_node_into_roles(self) -> None:
        """Test split_node_into_roles rules: root on strong beats, chord tones, head, percussion."""
        strong_node = BeatState(
            meter_id=VOCABS.meters.token_for_label("4/4").id,
            beat_in_bar=0,  # strong beat
            boundary_lvl=0,
            key_id=0,
            chord_id=VOCABS.chords.token_for_label("Cmaj").id,
            role_id=0,
            head_id=VOCABS.heads.token_for_label("root").id,
            groove_id=0,
        )
        weak_node = BeatState(
            meter_id=VOCABS.meters.token_for_label("4/4").id,
            beat_in_bar=1,  # weak beat
            boundary_lvl=0,
            key_id=0,
            chord_id=VOCABS.chords.token_for_label("Cmaj").id,
            role_id=0,
            head_id=VOCABS.heads.token_for_label("third").id,
            groove_id=0,
        )

        roles_strong = split_node_into_roles(strong_node, VOCABS, edo=12, beat_index=0)
        roles_weak = split_node_into_roles(weak_node, VOCABS, edo=12, beat_index=1)

        # 1. Bass: plays chord root on strong beat (pitch class 0 for Cmaj), silent on weak
        self.assertEqual(len(roles_strong["bass"]), 1)
        self.assertEqual(roles_strong["bass"][0].h % 12, 0)
        self.assertEqual(len(roles_weak["bass"]), 0)

        # 2. Harmony: plays chord tones (C, E, G -> 0, 4, 7)
        self.assertEqual(len(roles_strong["harmony"]), 3)
        harmony_pcs = {ev.h % 12 for ev in roles_strong["harmony"]}
        self.assertEqual(harmony_pcs, {0, 4, 7})

        # 3. Melody: plays existing line (head: root -> 0, third -> 4)
        self.assertEqual(len(roles_strong["melody"]), 1)
        self.assertEqual(roles_strong["melody"][0].h % 12, 0)
        self.assertEqual(len(roles_weak["melody"]), 1)
        self.assertEqual(roles_weak["melody"][0].h % 12, 4)

        # 4. Percussion: fixed pattern (strong: kick 36 + hat 42, weak: snare 38 + hat 42)
        perc_strong_pitches = {ev.h for ev in roles_strong["perc"]}
        perc_weak_pitches = {ev.h for ev in roles_weak["perc"]}
        self.assertEqual(perc_strong_pitches, {36, 42})
        self.assertEqual(perc_weak_pitches, {38, 42})

        # All roles read the same beat index (clock)
        for ev in roles_strong["bass"] + roles_strong["harmony"] + roles_strong["melody"] + roles_strong["perc"]:
            self.assertEqual(ev.ton, 0)
        for ev in roles_weak["harmony"] + roles_weak["melody"] + roles_weak["perc"]:
            self.assertEqual(ev.ton, 480)

    def test_each_role_can_be_enabled_alone_and_combined_in_sync(self) -> None:
        """Each role can be enabled alone and combined output stays in sync."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=4,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        base_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        score_bass = apply_arrangement(
            base_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles="bass",
        )
        score_harmony = apply_arrangement(
            base_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles="harmony",
        )
        score_melody = apply_arrangement(
            base_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles="melody",
        )
        score_perc = apply_arrangement(
            base_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles="perc",
        )
        score_all = apply_arrangement(
            base_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles="bass,harmony,melody,perc",
        )

        # Single roles contain only their track
        self.assertTrue(all(ev.track == "bass" for ev in score_bass.note_events))
        self.assertTrue(all(ev.track == "harmony" for ev in score_harmony.note_events))
        self.assertTrue(all(ev.track == "melody" for ev in score_melody.note_events))
        self.assertTrue(all(ev.track == "perc" for ev in score_perc.note_events))

        # Combined contains all roles and event count matches sum of individual roles
        total_individual = (
            len(score_bass) + len(score_harmony) + len(score_melody) + len(score_perc)
        )
        self.assertEqual(len(score_all), total_individual)

        # In sync: beat onsets align
        all_onsets = {ev.ton for ev in score_all.note_events}
        for s in (score_bass, score_harmony, score_melody, score_perc):
            for ev in s.note_events:
                self.assertIn(ev.ton, all_onsets)

    def test_roles_flag_off_matches_old_output_byte_identical(self) -> None:
        """With roles=None (flag off), output is byte-identical."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=4,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        old_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        new_score = apply_arrangement(
            old_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles=None,  # flag off
        )
        self.assertEqual(old_score.to_dict(), new_score.to_dict())


class TestArrangementTask4(unittest.TestCase):
    def test_section_layering_table_and_resolution(self) -> None:
        """Verify section layering table and 3-part fallback."""
        self.assertEqual(get_active_roles("intro"), {"harmony"})
        self.assertEqual(get_active_roles("verse"), {"harmony", "bass"})
        self.assertEqual(get_active_roles("climax"), {"bass", "harmony", "melody", "perc"})
        self.assertEqual(get_active_roles("start"), {"harmony"})
        self.assertEqual(get_active_roles("middle"), {"harmony", "bass"})
        self.assertEqual(get_active_roles("end"), {"bass", "harmony", "melody", "perc"})

        # 6 beats split into 3 equal parts (0, 1 -> start; 2, 3 -> middle; 4, 5 -> end)
        self.assertEqual(get_section_for_beat(0, 6), "start")
        self.assertEqual(get_section_for_beat(1, 6), "start")
        self.assertEqual(get_section_for_beat(2, 6), "middle")
        self.assertEqual(get_section_for_beat(3, 6), "middle")
        self.assertEqual(get_section_for_beat(4, 6), "end")
        self.assertEqual(get_section_for_beat(5, 6), "end")

    def test_layering_auto_silences_roles_and_off_plays_throughout(self) -> None:
        """A role is silent in sections where table says off; with off all enabled play throughout."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=6,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        base_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        # 1. With --layering off: all 4 enabled roles play throughout
        score_off = apply_arrangement(
            base_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles="bass,harmony,melody,perc",
            layering="off",
        )
        for b_idx in range(6):
            b_tracks = {
                ev.track
                for ev in score_off.note_events
                if ev.ton // 480 == b_idx
            }
            # Harmony, melody, perc always sound every beat; bass sounds on strong beats
            self.assertIn("harmony", b_tracks)
            self.assertIn("melody", b_tracks)
            self.assertIn("perc", b_tracks)

        # 2. With --layering auto:
        # Part 1 (beats 0, 1 = 'start'): only harmony active
        # Part 2 (beats 2, 3 = 'middle'): harmony + bass active
        # Part 3 (beats 4, 5 = 'end'): all four active
        score_auto = apply_arrangement(
            base_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles="bass,harmony,melody,perc",
            layering="auto",
        )

        for b_idx in (0, 1):  # start: harmony only
            b_tracks = {
                ev.track
                for ev in score_auto.note_events
                if ev.ton // 480 == b_idx
            }
            self.assertEqual(b_tracks, {"harmony"})

        for b_idx in (2, 3):  # middle: harmony + bass (melody, perc silent)
            b_tracks = {
                ev.track
                for ev in score_auto.note_events
                if ev.ton // 480 == b_idx
            }
            self.assertTrue(b_tracks.issubset({"harmony", "bass"}))
            self.assertNotIn("melody", b_tracks)
            self.assertNotIn("perc", b_tracks)

        for b_idx in (4, 5):  # end: all active
            b_tracks = {
                ev.track
                for ev in score_auto.note_events
                if ev.ton // 480 == b_idx
            }
            self.assertIn("melody", b_tracks)
            self.assertIn("perc", b_tracks)

    def test_layering_flag_off_matches_old_output_byte_identical(self) -> None:
        """With layering='off' and flags off, output is byte-identical."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=4,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        old_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        new_score = apply_arrangement(
            old_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles=None,
            subdivision=1,
            rhythm_variety="off",
            layering="off",  # flag off
        )
        self.assertEqual(old_score.to_dict(), new_score.to_dict())


class TestArrangementTask5(unittest.TestCase):
    def test_pick_rhythm_pattern_scales_density_with_tension(self) -> None:
        """Low tension uses sparse pattern, high tension uses dense pattern."""
        sparse_pattern = pick_rhythm_pattern(4, tension=0.1)
        dense_pattern = pick_rhythm_pattern(4, tension=0.99)

        self.assertLess(sum(sparse_pattern), sum(dense_pattern))
        self.assertLessEqual(sum(sparse_pattern), 2)
        self.assertEqual(sum(dense_pattern), 4)

    def test_dense_patterns_cluster_around_high_tension_nodes(self) -> None:
        """Dense patterns cluster around high-tension nodes."""
        # Low tension node: role hold, boundary none, Cmaj
        low_node = BeatState(
            meter_id=0,
            beat_in_bar=0,
            boundary_lvl=0,
            key_id=0,
            chord_id=VOCABS.chords.token_for_label("Cmaj").id,
            role_id=VOCABS.roles.token_for_label("hold").id,
            head_id=VOCABS.heads.token_for_label("root").id,
            groove_id=0,
        )
        # High tension node: role cad, boundary section, distant chord
        high_node = BeatState(
            meter_id=0,
            beat_in_bar=1,
            boundary_lvl=VOCABS.boundaries.token_for_label("section").id,
            key_id=6,
            chord_id=VOCABS.chords.token_for_label("F#maj").id,
            role_id=VOCABS.roles.token_for_label("cad").id,
            head_id=VOCABS.heads.token_for_label("root").id,
            groove_id=0,
        )
        path = (low_node, low_node, high_node, high_node)

        t_low = get_node_tension(low_node, VOCABS, 12, prev_node=low_node)
        t_high = get_node_tension(high_node, VOCABS, 12, prev_node=low_node)
        self.assertLess(t_low, t_high)

        # Baseline score with 1 note per beat
        base_score, _ = decode_path_to_score(
            path,
            decode_config=DecodeConfig(),
            vocabularies=VOCABS,
            edo=12,
            key=RNGKey(seed=42),
            include_terminal_state=True,
        )

        # Apply subdivision=4 with density_by_tension=True
        score = apply_arrangement(
            base_score,
            path,
            vocabularies=VOCABS,
            subdivision=4,
            density_by_tension=True,
        )

        # Count events in low-tension beats (0, 1) vs high-tension beats (2, 3)
        low_onsets = [ev for ev in score.note_events if ev.ton // 480 in (0, 1)]
        high_onsets = [ev for ev in score.note_events if ev.ton // 480 in (2, 3)]

        self.assertLess(len(low_onsets), len(high_onsets))

    def test_density_by_tension_flag_off_matches_old_output_byte_identical(self) -> None:
        """With density_by_tension=False and flags off, output is byte-identical."""
        seed = 42
        run_config = MethodARunConfig(
            total_beats=4,
            seed=seed,
            style_config=StyleConfig(
                allowed_meters=("4/4",),
                groove_families=("straight",),
            ),
        )
        plan_result, next_key = run_method_a(run_config, key=RNGKey(seed=seed))
        old_score, _ = decode_path_to_score(
            plan_result.path,
            decode_config=DecodeConfig(),
            vocabularies=plan_result.vocabularies,
            edo=12,
            key=next_key,
        )

        new_score = apply_arrangement(
            old_score,
            plan_result.path,
            vocabularies=plan_result.vocabularies,
            roles=None,
            subdivision=1,
            rhythm_variety="off",
            layering="off",
            density_by_tension=False,  # flag off
        )
        self.assertEqual(old_score.to_dict(), new_score.to_dict())


if __name__ == "__main__":
    unittest.main()
