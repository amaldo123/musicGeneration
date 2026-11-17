import unittest

from aimusic.compose import compose_score
from aimusic.compose.palettes import resolve_palette
from aimusic.compose.types import ComposerConfig
from aimusic.core.core_types import BeatState
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_tonal_context
from aimusic.decode import decode_path_to_score
from aimusic.planning.plans import PlanningSection


class TestComposerMin(unittest.TestCase):
    def setUp(self) -> None:
        self.vocabs = build_tonal_context(12).vocabularies
        self.sections = (
            PlanningSection("theme", 0, 16, 2, target_tension_arc=(0.2, 0.4)),
            PlanningSection("peak", 16, 32, 3, target_tension_arc=(0.7, 0.95)),
        )
        # Hand-built 8 bars in 4/4 (32 beats)
        # Meter 0 is 4/4, chords vary across bars
        self.path = tuple(
            BeatState(
                meter_id=0,
                beat_in_bar=b % 4,
                boundary_lvl=3 if b in (15, 31) else (1 if b % 4 == 0 else 0),
                key_id=0,
                chord_id=(b // 4) % len(self.vocabs.chords),
                role_id=self.vocabs.roles.token_for_label("cad" if b in (15, 31) else "hold").id,
                head_id=0,
                groove_id=0,
            )
            for b in range(32)
        )

    def test_replay_determinism(self) -> None:
        """compose_score twice with the same key and humanize=0 gives identical events."""
        cfg = ComposerConfig(humanize=0.0, drafts=2)
        score1, _ = compose_score(
            self.path,
            key=RNGKey(123),
            vocabularies=self.vocabs,
            sections=self.sections,
            cfg=cfg,
        )
        score2, _ = compose_score(
            self.path,
            key=RNGKey(123),
            vocabularies=self.vocabs,
            sections=self.sections,
            cfg=cfg,
        )
        self.assertEqual(score1.note_events, score2.note_events)

    def test_seed_variety(self) -> None:
        """Two different keys give different per-bar onset sets in at least half of non-drum bars."""
        cfg = ComposerConfig(humanize=0.0, drafts=1)
        score_a, _ = compose_score(
            self.path,
            key=RNGKey(101),
            vocabularies=self.vocabs,
            sections=self.sections,
            cfg=cfg,
        )
        score_b, _ = compose_score(
            self.path,
            key=RNGKey(909),
            vocabularies=self.vocabs,
            sections=self.sections,
            cfg=cfg,
        )

        ticks_per_bar = 4 * 480
        total_bars = 8

        diff_count = 0
        for b in range(total_bars):
            bar_start = b * ticks_per_bar
            bar_end = (b + 1) * ticks_per_bar
            onsets_a = {
                (e.track, e.ton - bar_start)
                for e in score_a.note_events
                if e.track != "drums" and bar_start <= e.ton < bar_end
            }
            onsets_b = {
                (e.track, e.ton - bar_start)
                for e in score_b.note_events
                if e.track != "drums" and bar_start <= e.ton < bar_end
            }
            if onsets_a != onsets_b:
                diff_count += 1

        self.assertGreaterEqual(diff_count, total_bars // 2)

    def test_layering(self) -> None:
        """In the peak bar(s), at least 4 tracks have overlapping notes, and active tracks <= cfg.layers."""
        cfg = ComposerConfig(layers=6, humanize=0.0)
        score, diag = compose_score(
            self.path,
            key=RNGKey(77),
            vocabularies=self.vocabs,
            sections=self.sections,
            cfg=cfg,
        )

        # Check peak bars (bars 4-7, ticks 7680 - 15360)
        ticks_per_bar = 4 * 480
        peak_bar_4_start = 4 * ticks_per_bar
        peak_bar_4_end = 8 * ticks_per_bar

        # Check max active tracks in any tick within peak section
        peak_events = [
            e for e in score.note_events
            if peak_bar_4_start <= e.ton < peak_bar_4_end
        ]

        # Gather sample ticks in peak bars
        sample_ticks = sorted({e.ton for e in peak_events})
        max_overlapping_tracks = 0
        for t in sample_ticks:
            active_tracks = {e.track for e in peak_events if e.ton <= t < e.toff}
            if len(active_tracks) > max_overlapping_tracks:
                max_overlapping_tracks = len(active_tracks)

        self.assertGreaterEqual(max_overlapping_tracks, 4)

        # Active-track count never exceeds cfg.layers across all bars
        for count in diag.get("active_tracks_per_bar", ()):
            self.assertLessEqual(count, cfg.layers)

    def test_duration_and_bounds(self) -> None:
        """The score's last toff is within one bar of expected; 0 <= ton < toff; pitch inside register."""
        cfg = ComposerConfig(humanize=0.4)
        score, _ = compose_score(
            self.path,
            key=RNGKey(42),
            vocabularies=self.vocabs,
            sections=self.sections,
            cfg=cfg,
        )

        expected_ticks = 32 * 480  # 15360
        ticks_per_bar = 4 * 480     # 1920

        last_toff = max(e.toff for e in score.note_events)
        self.assertGreaterEqual(last_toff, expected_ticks - ticks_per_bar)
        self.assertLessEqual(last_toff, expected_ticks + ticks_per_bar)

        palette = resolve_palette(cfg.preset)
        for e in score.note_events:
            self.assertGreaterEqual(e.ton, 0)
            self.assertLess(e.ton, e.toff)
            inst = palette.get_instrument(e.track)
            if inst is not None:
                self.assertGreaterEqual(e.h, inst.low)
                self.assertLessEqual(e.h, inst.high)

    def test_legacy_untouched(self) -> None:
        """decode_path_to_score(..., composer='legacy') equals call without argument."""
        path_4 = self.path[:4]
        score_legacy, key1 = decode_path_to_score(
            path_4,
            key=RNGKey(42),
            vocabularies=self.vocabs,
            composer="legacy",
        )
        score_default, key2 = decode_path_to_score(
            path_4,
            key=RNGKey(42),
            vocabularies=self.vocabs,
        )
        self.assertEqual(score_legacy.note_events, score_default.note_events)
        self.assertEqual(key1, key2)


if __name__ == "__main__":
    unittest.main()
