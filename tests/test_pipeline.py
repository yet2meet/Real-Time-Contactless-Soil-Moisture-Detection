import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code1"))

from data_pipeline import build_examples, capture_windows, rolling_features
from filter import filter_phase_data, optimal_multi_modal_filter
from ml_pipeline import buffered_splits, capture_splits, fit_window_model
from noise_analyzer import analyze_noise_profile, calculate_carrier_sensitivity
from pcap_parser import OCCUPIED_BINS, read_capture
from predict import predict_capture
from window_model import WindowModel


class CaptureTests(unittest.TestCase):
    fixture = ROOT / "pi_share" / "v0_0.pcap"

    def test_known_capture_decodes_payload_and_metadata(self):
        capture = read_capture(self.fixture)
        self.assertEqual(capture.csi.shape, (200, 64))
        self.assertEqual(capture.chanspec[0], 0x100B)
        self.assertEqual(capture.rssi[0], -35)
        self.assertEqual(capture.frame_control[0], 0x08)
        self.assertAlmostEqual(capture.timestamps[0], 1775558321.466724)
        np.testing.assert_array_equal(capture.csi[0, :3], [-65 + 34j, -226, -264 + 4j])
        self.assertEqual(len(OCCUPIED_BINS), 52)
        self.assertEqual(np.intersect1d(OCCUPIED_BINS, [0, *range(27, 38)]).size, 0)

    def test_bandwidth_mismatch_and_truncation_fail_before_decode(self):
        data = bytearray(self.fixture.read_bytes())
        first_packet_length = struct.unpack_from("<I", data, 32)[0]
        first_packet = data[: 40 + first_packet_length]
        bad_bandwidth = bytearray(first_packet)
        struct.pack_into("<H", bad_bandwidth, 40 + 42 + 14, 0x200B)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pcap"
            for payload, error in [(bad_bandwidth, "expected 20 MHz"), (first_packet[:-1], "truncated PCAP packet")]:
                with self.subTest(error=error):
                    path.write_bytes(payload)
                    with self.assertRaisesRegex(ValueError, error):
                        read_capture(path)

    def test_window_features_use_only_the_selected_data_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / self.fixture.name).write_bytes(self.fixture.read_bytes())
            examples, radio = build_examples(data_dir, None, None, 20, 5)
        example = examples[0]
        raw = read_capture(self.fixture)
        self.assertEqual(example.quality["selected_packets"], np.sum(raw.frame_control == 0x08))
        self.assertEqual(example.quality["sources_seen"], 2)
        self.assertEqual(example.features.shape[1], 1 + 2 * len(OCCUPIED_BINS))
        self.assertEqual(example.filtered_amplitude.shape, (len(example.features), 2 * len(OCCUPIED_BINS)))
        self.assertEqual(example.filtered_phase.shape, (len(example.features), 2 * (len(OCCUPIED_BINS) - 2)))
        self.assertEqual(example.raw_phase.shape, example.filtered_phase.shape)
        self.assertTrue(np.isfinite(example.features).all())
        self.assertTrue(np.isfinite(example.filtered_amplitude).all())
        self.assertTrue(np.isfinite(example.filtered_phase).all())
        self.assertEqual(radio["chanspec"], "0x100b")
        json.dumps(example.quality, allow_nan=False)

    def test_rolling_features_ignore_future_windows_and_reset_after_gaps(self):
        csi = read_capture(self.fixture).csi[:30, OCCUPIED_BINS]
        times = np.r_[np.arange(20), np.arange(40, 50)]
        windows = capture_windows(times, 10, 5, "test")
        self.assertEqual(windows, [(0, 0, 10), (0, 10, 20), (20, 20, 30)])
        all_rows = rolling_features(csi, times, windows, 10)
        prefix = rolling_features(csi[:20], times[:20], windows[:2], 10)
        np.testing.assert_array_equal(prefix, all_rows[:2])
        first = rolling_features(csi[:10], times[:10], windows[:1], 10)
        np.testing.assert_array_equal(first, all_rows[:1])

    def test_model_export_and_unlabeled_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("v0_0.pcap", "v1_0.pcap"):
                (folder / name).write_bytes((self.fixture.parent / name).read_bytes())
            examples, radio = build_examples(folder, None, None, 20, 5)
            incoming = folder / "unlabeled.pcap"
            incoming.write_bytes(self.fixture.read_bytes())
            for classification in (True, False):
                model = fit_window_model(examples, classification)
                path = folder / "model.npz"
                model.save(path, radio, 20, 5)
                loaded, metadata = WindowModel.load(path)
                report = predict_capture(incoming, loaded, metadata)
                scores = model.scores(examples[0].rolling)
                self.assertAlmostEqual(report["prediction"], float(model.predict(scores.mean(axis=0))))
                np.testing.assert_allclose([row["prediction"] for row in report["windows"]], model.predict(scores))
                metadata["radio"]["chanspec"] = "0x1001"
                with self.assertRaisesRegex(ValueError, "differs from training"):
                    predict_capture(incoming, loaded, metadata)


class ThesisFilterTests(unittest.TestCase):
    def test_batched_carriers_match_individual_filters(self):
        data = np.arange(48, dtype=float).reshape(16, 3) ** 2
        data[8, 1] = 8000
        profile = {"pulse_ratio": np.array([0, 0.003, 0.01]), "snr_array": np.array([5, 15, 25])}
        result, params = optimal_multi_modal_filter(data, profile)
        self.assertEqual(params["med_window"], [3, 5, 7])
        self.assertEqual(params["alpha"], [0.1, 0.5, 0.8])
        for idx in range(3):
            per_channel = {key: value[[idx]] for key, value in profile.items()}
            expected, _ = optimal_multi_modal_filter(data[:, [idx]], per_channel)
            np.testing.assert_allclose(result[:, idx], expected[:, 0])

    def test_cascade_preserves_constant_amplitude_and_handles_short_segments(self):
        for length in (2, 16):
            with self.subTest(length=length):
                signal = np.broadcast_to([7.0, 0.0], (length, 2))
                with np.errstate(all="raise"):
                    filtered, _ = optimal_multi_modal_filter(signal, analyze_noise_profile(signal))
                np.testing.assert_allclose(filtered, signal)

    def test_phase_filter_can_skip_undefined_tones(self):
        phase = np.array([[0.5, np.nan], [np.nan, np.nan], [0.5, np.nan], [0.5, np.nan]])
        result = filter_phase_data(phase)
        np.testing.assert_allclose(result, phase, equal_nan=True)

    def test_pearson_weights_use_continuous_targets_including_zero(self):
        targets = np.array([0.0, 0.2, 0.4, 0.8])
        amplitude = np.column_stack((3 * targets, 1 - targets, np.ones(len(targets))))
        np.testing.assert_allclose(calculate_carrier_sensitivity(amplitude, targets), [0.5, 0.5, 0])
        np.testing.assert_allclose(calculate_carrier_sensitivity(amplitude, np.ones(len(targets))), [1 / 3] * 3)


class SplitTests(unittest.TestCase):
    def test_joint_fit_gives_each_recording_equal_weight_and_masks_constants(self):
        owners = np.array([0, 0, 0, 1])
        targets = np.array([0.0, 0.0, 0.0, 10.0])
        windows = np.array([[0, 5], [1, 5], [2, 5], [9, 5]], dtype=float)
        model = WindowModel.fit(windows, targets, owners, classification=True)
        self.assertAlmostEqual(model.mean[0], 5)
        self.assertEqual(model.scale[1], 0)
        np.testing.assert_allclose(model.scores(windows), model.scores(windows + [0, 1000]))

    def test_buffered_folds_exclude_temporal_neighbors_even_at_label_boundaries(self):
        times = np.arange(20)[::-1]
        levels = times // 10
        seen = []
        for train, test in buffered_splits(levels, times, 5):
            self.assertTrue(np.all(np.abs(times[train, None] - times[test]) > 1))
            self.assertEqual(sorted(np.bincount(levels[test])), [2, 2])
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(len(times))))

    def test_every_manifest_group_lands_in_one_test_fold(self):
        targets = np.array([0.12, 0.22, 0.13, 0.21, 0.15, 0.31])
        groups = np.array(["day1", "day1", "day2", "day2", "day3", "day3"])
        seen = []
        for train, test in capture_splits(targets, groups, 3, nominal_levels=False):
            self.assertTrue(set(groups[train]).isdisjoint(groups[test]))
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(len(targets))))

    def test_nominal_split_preserves_levels_without_splitting_captures(self):
        targets = np.repeat([0, 10, 20], 5)
        seen = []
        for train, test in capture_splits(targets, np.arange(len(targets)), 5, nominal_levels=True):
            self.assertTrue(set(train).isdisjoint(test))
            self.assertEqual(set(targets[test]), {0, 10, 20})
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(len(targets))))


if __name__ == "__main__":
    unittest.main()
