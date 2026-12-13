import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code1"))

from data_pipeline import build_examples
from filter import filter_phase_data, optimal_multi_modal_filter
from ml_pipeline import capture_splits
from noise_analyzer import analyze_noise_profile, calculate_carrier_sensitivity
from pcap_parser import OCCUPIED_BINS, read_capture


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


class ThesisFilterTests(unittest.TestCase):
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
