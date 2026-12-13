"""Build capture-level inputs without mixing transmitters or sampling windows."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pcap_parser import CSI_BINS, DATA_FRAME, OCCUPIED_BINS, read_capture


@dataclass
class CaptureExample:
    name: str
    target: float
    group: str
    features: np.ndarray
    quality: dict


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
        selected = (capture.source == source_mac) & (capture.frame_control == DATA_FRAME)
        radio_profiles.update(zip(capture.chanspec[selected], capture.core_stream[selected]))
        csi = capture.csi[selected][:, OCCUPIED_BINS]
        usable = np.any(csi != 0, axis=1)
        timestamps = capture.timestamps[selected][usable]
        rssi = capture.rssi[selected][usable]
        order = np.argsort(timestamps, kind="stable")
        timestamps, rssi = timestamps[order], rssi[order]
        amplitude = np.log1p(np.abs(csi[usable][order]))
        if timestamps.size < min_packets:
            raise ValueError(f"{name}: too few usable data frames from the selected source")

        window_id = np.floor((timestamps - timestamps[0]) / window_seconds)
        boundaries = np.flatnonzero(np.diff(window_id)) + 1
        windows = []
        used_packets = 0
        for indices in np.split(np.arange(timestamps.size), boundaries):
            if indices.size < min_packets:
                continue
            lower, median, upper = np.quantile(amplitude[indices], [0.25, 0.5, 0.75], axis=0)
            windows.append(np.r_[np.median(rssi[indices]), median, upper - lower])
            used_packets += indices.size
        if not windows:
            raise ValueError(f"{name}: no time window has at least {min_packets} usable packets")

        quality = {
            "first_packet_unix": float(timestamps[0]),
            "duration_seconds": float(timestamps[-1] - timestamps[0]),
            "csi_packets": int(capture.timestamps.size),
            "sources_seen": int(np.unique(capture.source).size),
            "selected_packets": int(selected.sum()),
            "usable_packets": int(usable.sum()),
            "packets_in_windows": used_packets,
            "windows": len(windows),
        }
        examples.append(CaptureExample(name, target, group, np.vstack(windows), quality))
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
