import hashlib
import tempfile
import unittest
from pathlib import Path

from aimusic.arrangement import apply_arrangement, get_subbeat_slots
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


if __name__ == "__main__":
    unittest.main()
