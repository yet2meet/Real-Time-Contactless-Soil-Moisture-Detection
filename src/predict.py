"""Apply a fitted CSI model to a new, unlabeled PCAP recording."""

import argparse
import json
from pathlib import Path

from data_pipeline import capture_windows, rolling_features, select_frames
from pcap_parser import DATA_FRAME, OCCUPIED_BINS, read_capture
from window_model import WindowModel


def predict_capture(path, model, metadata):
    radio = metadata["radio"]
    if radio["occupied_bins"] != OCCUPIED_BINS.tolist() or int(radio["frame_control"], 16) != DATA_FRAME:
        raise ValueError("model feature layout differs from the decoder")
    csi, timestamps, _, profile, _ = select_frames(read_capture(path), radio["source_mac"], path.name)
    if profile != (int(radio["chanspec"], 16), radio["core_stream"]):
        raise ValueError("channel, radio core or spatial stream differs from training")
    seconds = metadata["window_seconds"]
    intervals = capture_windows(timestamps, seconds, metadata["min_packets"], path.name)
    features = rolling_features(csi, timestamps, intervals, seconds)
    scores = model.scores(features)
    return {
        "capture": path.name,
        "task": metadata["task"],
        "prediction": float(model.predict(scores.mean(axis=0))),
        "windows": [
            {"first_packet_unix": float(timestamps[start]), "packets": int(stop - start),
             "prediction": float(prediction)}
            for (_, start, stop), prediction in zip(intervals, model.predict(scores))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    try:
        model, metadata = WindowModel.load(args.model)
        result = predict_capture(args.capture, model, metadata)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
