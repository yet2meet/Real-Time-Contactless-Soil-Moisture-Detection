"""Build capture-level inputs without mixing transmitters or sampling windows."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from filter import filter_phase_data, optimal_multi_modal_filter
from noise_analyzer import analyze_noise_profile
from pcap_parser import CSI_BINS, DATA_FRAME, OCCUPIED_BINS, read_capture


ADJACENT_BINS = np.diff(OCCUPIED_BINS) == 1


@dataclass
class CaptureExample:
    name: str
    target: float
    group: str
    features: np.ndarray
    filtered_amplitude: np.ndarray
    raw_phase: np.ndarray
    filtered_phase: np.ndarray
    quality: dict
    rolling: np.ndarray
    window_starts: np.ndarray


def _capture_specs(data_dir, manifest):
    paths = {path.name: path for path in sorted(data_dir.glob("*.pcap"))}
    if not paths:
        raise ValueError(f"no .pcap files in {data_dir}")
    if manifest is None:
        for name, path in paths.items():
            match = re.fullmatch(r"v(\d+)_\d+\.pcap", name)
            if not match:
                raise ValueError(f"{name}: use v<level>_<index>.pcap or supply --manifest")
            yield path, float(int(match[1]) * 10), name
        return

    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"capture", "target", "group"}.issubset(reader.fieldnames or ()):
            raise ValueError("manifest needs capture, target and group columns")
        for row in reader:
            name = (row["capture"] or "").strip()
            group = (row["group"] or "").strip()
            try:
                path = paths.pop(name)
                target = float(row["target"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"manifest line {reader.line_num}: unknown/duplicate capture or invalid target") from error
            if not group or not np.isfinite(target):
                raise ValueError(f"manifest line {reader.line_num}: expected a group and a finite target")
            yield path, target, group


def _filtered_signals(csi, timestamps, gap_limit):
    amplitude = np.abs(csi)
    pairs = (csi[:, 1:] * csi[:, :-1].conj())[:, ADJACENT_BINS]
    relative_phase = np.where(pairs != 0, np.angle(pairs), np.nan)

    # Reset filter state across outages, including phase unwrapping.
    boundaries = np.flatnonzero(np.diff(timestamps) > gap_limit) + 1
    filtered_amplitude = np.empty_like(amplitude)
    filtered_phase = np.empty_like(relative_phase)
    for segment in np.split(np.arange(len(csi)), boundaries):
        segment_amp = amplitude[segment]
        filtered_amplitude[segment], _ = optimal_multi_modal_filter(
            segment_amp, analyze_noise_profile(segment_amp),
        )
        filtered_phase[segment] = filter_phase_data(relative_phase[segment])
    return np.log1p(np.maximum(filtered_amplitude, 0)), relative_phase, filtered_phase


def _window_amplitude(amplitude):
    lower, median, upper = np.quantile(amplitude, [0.25, 0.5, 0.75], axis=0)
    return np.r_[median, upper - lower]


def _window_phase(phase):
    valid_count = np.maximum(np.isfinite(phase).sum(axis=0), 1)
    return np.r_[np.nansum(np.cos(phase), axis=0), np.nansum(np.sin(phase), axis=0)] / np.tile(valid_count, 2)


def select_frames(capture, source_mac, name):
    selected = (capture.source == source_mac) & (capture.frame_control == DATA_FRAME)
    profiles = set(zip(capture.chanspec[selected], capture.core_stream[selected]))
    if not profiles:
        raise ValueError(f"{name}: no data frames from the selected source")
    if len(profiles) != 1:
        raise ValueError(f"{name}: selected frames span different channels, radio cores or spatial streams")
    indices = np.flatnonzero(selected)
    csi = capture.csi[indices][:, OCCUPIED_BINS]
    usable = np.any(csi != 0, axis=1)
    order = np.argsort(capture.timestamps[indices[usable]], kind="stable")
    kept = indices[usable][order]
    return csi[usable][order], capture.timestamps[kept], capture.rssi[kept], profiles.pop(), len(indices)


def capture_windows(timestamps, window_seconds, min_packets, name):
    if len(timestamps) < min_packets:
        raise ValueError(f"{name}: too few usable data frames from the selected source")
    offsets = timestamps - timestamps[0]
    ids = np.floor(offsets / window_seconds)
    edges = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    windows = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop - start >= min_packets:
            context = np.searchsorted(ids, ids[start] - 1)
            windows.append((context, start, stop))
    if not windows:
        raise ValueError(f"{name}: no time window has at least {min_packets} usable packets")
    return windows


def rolling_features(csi, timestamps, windows, window_seconds):
    """Use one preceding interval for filter history, then summarize the current one."""
    rows = []
    for context, start, stop in windows:
        amplitude, raw, smoothed = _filtered_signals(
            csi[context:stop], timestamps[context:stop], window_seconds,
        )
        current = slice(start - context, None)
        rows.append(np.r_[
            _window_amplitude(amplitude[current]),
            _window_phase(raw[current]),
            _window_phase(smoothed[current]),
        ])
    return np.vstack(rows)


def build_examples(data_dir: Path, manifest: Path | None, source_mac: str | None,
                   window_seconds: float, min_packets: int):
    captures = [(path.name, target, group, read_capture(path))
                for path, target, group in _capture_specs(data_dir, manifest)]
    if not captures:
        raise ValueError("manifest contains no captures")
    sources = set()
    for _, _, _, capture in captures:
        sources.update(capture.source[capture.frame_control == DATA_FRAME])
    if not sources:
        raise ValueError("captures contain no non-QoS data frames (frame control 0x08)")
    if source_mac is None:
        if len(sources) != 1:
            raise ValueError("expected one data-frame sender; specify --source-mac if there are several")
        source_mac = str(sources.pop())
    elif source_mac not in sources:
        raise ValueError("--source-mac did not send any non-QoS data frames in the input captures")

    examples = []
    radio_profiles = set()
    for name, target, group, capture in captures:
        csi, timestamps, rssi, profile, selected_count = select_frames(capture, source_mac, name)
        radio_profiles.add(profile)
        intervals = capture_windows(timestamps, window_seconds, min_packets, name)
        amplitude = np.log1p(np.abs(csi))
        filtered_amplitude, relative_phase, filtered_phase = _filtered_signals(csi, timestamps, window_seconds)

        windows = []
        amplitude_windows = []
        raw_phase_windows = []
        phase_windows = []
        used_packets = 0
        for _, start, stop in intervals:
            indices = slice(start, stop)
            windows.append(np.r_[np.median(rssi[indices]), _window_amplitude(amplitude[indices])])
            amplitude_windows.append(_window_amplitude(filtered_amplitude[indices]))
            raw_phase_windows.append(_window_phase(relative_phase[indices]))
            phase_windows.append(_window_phase(filtered_phase[indices]))
            used_packets += stop - start

        quality = {
            "first_packet_unix": float(timestamps[0]),
            "duration_seconds": float(timestamps[-1] - timestamps[0]),
            "csi_packets": int(capture.timestamps.size),
            "sources_seen": int(np.unique(capture.source).size),
            "selected_packets": selected_count,
            "usable_packets": len(timestamps),
            "median_rssi": float(np.median(rssi)),
            "packets_in_windows": int(used_packets),
            "windows": len(windows),
        }
        examples.append(CaptureExample(
            name, target, group, np.vstack(windows), np.vstack(amplitude_windows),
            np.vstack(raw_phase_windows), np.vstack(phase_windows), quality,
            rolling_features(csi, timestamps, intervals, window_seconds),
            np.array([timestamps[start] for _, start, _ in intervals]),
        ))
    if len(radio_profiles) != 1:
        raise ValueError("selected frames span different channels, radio cores or spatial streams")
    chanspec, core_stream = radio_profiles.pop()
    return examples, {
        "source_mac": source_mac,
        "frame_control": hex(DATA_FRAME),
        "chanspec": f"0x{chanspec:04x}",
        "core_stream": int(core_stream),
        "raw_csi_bins": CSI_BINS,
        "occupied_bins": OCCUPIED_BINS.tolist(),
    }
