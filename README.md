# Real-Time Contactless Soil Moisture Detection

This offline evaluation uses Wi-Fi channel state information (CSI) captured by a Raspberry Pi 4B with Nexmon. The repository includes 50 captures from one historical collection run.

## Run the evaluation

With Python 3.11 or newer, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python code1/main.py
python -m unittest discover -s tests -v
```

The command prints its report directory under `results/`. Each run writes `metrics.json`, `capture_quality.csv`, and `oof_predictions.csv`. The prediction report contains one held-out prediction per capture and model, along with the fold and group.

The reader supports classic Ethernet PCAP with BCM43455C0 Nexmon 20 MHz UDP/5500 CSI. It checks the channel specification against the payload size and reads all 64 complex bins. The bundled captures use channel 11. The evaluator selects non-QoS data frames (`0x08`) from one transmitter and uses the 52 occupied FFT bins shared by 20 MHz legacy OFDM and HT. If multiple transmitters have matching data frames, supply `--source-mac`. The default 20-second windows require at least five usable packets and summarize log magnitude with per-bin medians and interquartile ranges. Use `--help` for the available options.

## Evaluate another collection

Supply a CSV manifest with the PCAP filename, numeric reference target, and experiment group. Use the same group for captures that must stay together, such as captures from one collection session when evaluating across sessions. Keep the target units consistent across rows.

```csv
capture,target,group
sample-a.pcap,18.2,session-a
sample-b.pcap,23.8,session-b
```

```bash
python code1/main.py --data-dir captures --manifest labels.csv --folds 2
```

With a manifest, entire groups are held out together. The bundled files use filename-derived nominal levels `0, 10, 20, 30, 40` and stratified capture-level folds. Use measured volumetric water content as the reference target when testing continuous moisture estimation across independent sessions.

## Bundled-capture results

The default five-fold run decoded 9,440 CSI packets, selected 7,144 non-QoS data frames, and produced 708 windows. Scores are calculated once per held-out PCAP after aggregating its window predictions. MAE is in nominal-label units.

| Model or control | MAE | R² |
| --- | ---: | ---: |
| Training median | 12.000 | 0.0000 |
| Capture time only | 0.200 | 0.9900 |
| RSSI Ridge | 9.982 | 0.3574 |
| CSI Ridge | 6.757 | 0.6496 |
| CSI XGBoost | 7.171 | 0.6013 |

The nominal levels were captured in chronological blocks. The time-only control quantifies this confounding, and the scores describe separation within the recorded collection run. An independent grouped evaluation needs repeated sessions with shuffled moisture levels and a measured reference.

The packet format and carrier ordering follow the [Nexmon CSI documentation](https://github.com/seemoo-lab/nexmon_csi#faq) and its [FFT plotting code](https://github.com/seemoo-lab/nexmon_csi/blob/master/utils/matlab/plotcsi.m).
