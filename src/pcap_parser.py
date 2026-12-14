"""Read Nexmon CSI exported by the BCM43455C0 in the bundled captures."""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PCAP_FORMATS = {
    b"\xd4\xc3\xb2\xa1": ("<", 1_000_000),
    b"\xa1\xb2\xc3\xd4": (">", 1_000_000),
    b"\x4d\x3c\xb2\xa1": ("<", 1_000_000_000),
    b"\xa1\xb2\x3c\x4d": (">", 1_000_000_000),
}
NEXMON_HEADER = struct.Struct("<HbB6sHHHH")
CSI_PORT = 5500
CSI_BINS = 64
# Raw FFT order is 0..31, -32..-1. Use the 52 occupied bins common
# to 20 MHz legacy OFDM and HT, including the pilot bins.
OCCUPIED_BINS = np.r_[1:27, 38:64]
DATA_FRAME = 0x08


@dataclass
class Capture:
    timestamps: np.ndarray
    source: np.ndarray
    frame_control: np.ndarray
    rssi: np.ndarray
    sequence: np.ndarray
    chanspec: np.ndarray
    core_stream: np.ndarray
    csi: np.ndarray


def _udp_payload(frame):
    # Nexmon's synthetic Ethernet encapsulation. The IPv4 length excludes
    # any link-layer trailer (both forms occur in the checked-in captures).
    if len(frame) < 34 or frame[12:14] != b"\x08\x00" or frame[23] != 17:
        return None
    ip_header_size = (frame[14] & 0x0F) * 4
    udp_start = 14 + ip_header_size
    if frame[14] >> 4 != 4 or ip_header_size < 20 or len(frame) < udp_start + 8:
        return None
    if struct.unpack_from("!H", frame, 20)[0] & 0x3FFF:
        return None
    _, destination, udp_size = struct.unpack_from("!HHH", frame, udp_start)
    if destination != CSI_PORT:
        return None
    ip_size = struct.unpack_from("!H", frame, 16)[0]
    if udp_size < 8 or udp_size != ip_size - ip_header_size or udp_start + udp_size > len(frame):
        raise ValueError("invalid or truncated Nexmon UDP payload")
    return frame[udp_start + 8 : udp_start + udp_size]


def _decode_payload(payload):
    if len(payload) < NEXMON_HEADER.size:
        raise ValueError("truncated Nexmon header")
    magic, rssi, fc, source, sequence, core_stream, chanspec, chip = NEXMON_HEADER.unpack_from(payload)
    if magic != 0x1111 or chip != 0x65:
        raise ValueError("expected a BCM43455C0 Nexmon CSI packet")
    if chanspec & 0x3800 != 0x1000:
        raise ValueError(f"expected 20 MHz CSI, got chanspec 0x{chanspec:04x}")
    if len(payload) != NEXMON_HEADER.size + 4 * CSI_BINS:
        raise ValueError(f"expected {CSI_BINS} complex CSI bins for 20 MHz")
    iq = np.frombuffer(payload, dtype="<i2", offset=NEXMON_HEADER.size).reshape(CSI_BINS, 2)
    return source.hex(":"), fc, rssi, sequence, chanspec, core_stream & 0x3F, iq[:, 0] + 1j * iq[:, 1]


def read_capture(path: Path) -> Capture:
    rows = []
    with path.open("rb") as file:
        header = file.read(24)
        if len(header) != 24 or header[:4] not in PCAP_FORMATS:
            raise ValueError(f"{path.name}: expected a classic PCAP file")
        endian, ticks_per_second = PCAP_FORMATS[header[:4]]
        link_type = struct.unpack_from(endian + "I", header, 20)[0] & 0xFFFF
        if link_type != 1:
            raise ValueError(f"{path.name}: expected Ethernet link type")
        record_header = struct.Struct(endian + "IIII")
        index = 0
        while record := file.read(record_header.size):
            index += 1
            try:
                if len(record) != record_header.size:
                    raise ValueError("truncated PCAP packet header")
                seconds, ticks, captured, original = record_header.unpack(record)
                if captured > min(original, 65_535) or ticks >= ticks_per_second:
                    raise ValueError("invalid PCAP packet length or timestamp")
                frame = file.read(captured)
                if len(frame) != captured:
                    raise ValueError("truncated PCAP packet")
                payload = _udp_payload(frame)
                if payload is not None:
                    timestamp = seconds + ticks / ticks_per_second
                    rows.append((timestamp, *_decode_payload(payload)))
            except ValueError as error:
                raise ValueError(f"{path.name}, packet {index}: {error}") from error
    if not rows:
        raise ValueError(f"{path.name}: no Nexmon CSI packets")
    return Capture(*(np.asarray(column) for column in zip(*rows)))
