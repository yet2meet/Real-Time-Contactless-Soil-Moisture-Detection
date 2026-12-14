# Real-Time Contactless Soil Moisture Detection

Estimate soil moisture levels from Raspberry Pi 4B Nexmon Wi-Fi channel state information (CSI). The bundled experiment has 50 captures in one historical session. It supports five-level recognition, grouped validation with measured targets, and replay of new PCAP files using an exported model.

## Run the evaluation

With Python 3.11 or newer, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python src/main.py --export-model
python src/main.py --buffered
python -m unittest discover -s tests -v
```

Each run prints a directory under `results/`. The reports include packet counts and median RSSI in `capture_quality.csv`, held-out predictions by recording in `oof_predictions.csv`, and the joint model's individual window predictions in `oof_windows.csv`. In `metrics.json`, confusion matrices use actual levels as rows and predicted levels as columns, in the order shown in `levels`.

The default split holds out whole captures, stratified by filename level. The `--buffered` stress test sorts by packet time, holds out a contiguous block per level, and excludes each test recording's immediate neighbors from training, including neighbors across level boundaries. Each recording appears once as a test case. The fold metadata lists the additional exclusions.

## Predict an unlabeled recording

The `--export-model` run fits the joint model on all supplied data after cross-validation. Pass the printed model path and a recording from the same radio setup.

```bash
python src/predict.py --model results/run-EXAMPLE/window_model.npz new-capture.pcap
```

The JSON result gives one estimate per usable window and a pooled estimate for the recording. A window uses its own packets and at most the preceding interval for filter history. Its last interval is emitted at end of file if enough packets arrived. The filename supplies no prediction input. Use the held-out reports to assess accuracy. The exported model has seen every training file.

The reader supports classic Ethernet PCAP with BCM43455C0 Nexmon 20 MHz UDP/5500 CSI. It checks the channel specification against the payload size and reads all 64 complex bins. The bundled captures use channel 11. The evaluator selects non-QoS data frames (`0x08`) from one transmitter and uses the 52 occupied FFT bins shared by 20 MHz legacy OFDM and HT. If multiple transmitters have matching data frames, supply `--source-mac`. The default 20-second windows require at least five usable packets. Use `--help` for the available options.

## Thesis method

- **Adaptive amplitude denoising (Chapter 4.2).** Per-carrier impulse rate and amplitude stability guide the median–exponential stage. The cascade then applies db2 wavelet shrinkage with up to two Mallat decomposition levels, followed by Wiener smoothing. The filters reset at gaps longer than the window duration. The evaluator summarizes raw and filtered log magnitude over the same windows with per-bin medians and interquartile ranges.
- **Relative phase (Chapter 4.2).** The phase branch uses differences between adjacent occupied bins to cancel per-frame common phase offsets, followed by temporal unwrapping, median smoothing and single-level db2 shrinkage. Windows use circular summaries. The evaluation also runs the same relative-phase features without smoothing to measure the effect of the phase filter.
- **Subcarrier sensitivity and masking (Chapters 4.3 and 5.1).** Each fold fits a low-variance mask and normalizes absolute Pearson correlations using only training captures. Correlations use one filtered amplitude summary per training capture. XGBoost uses them as feature-sampling weights. The report records the weights for every fold in the order listed in `radio.occupied_bins`.

The original XGBoost regression comparisons use centered filters over each complete capture. The rolling model recomputes the cascade on bounded history and combines filtered amplitude with both original and smoothed relative phase. Each recording has the same total training weight. Training-fold feature medians determine absolute Pearson sensitivity, shrunk halfway toward uniform weights. This controls XGBoost feature sampling and feature distances in an RBF kernel ridge model.

For discrete levels, the joint model averages XGBoost class probabilities with nonnegative, normalized kernel scores and pools the votes across windows. For regression it averages the two numeric predictions. The exported archive contains the radio profile, window parameters, scaling, kernel reference vectors and tree model. All inference here is PCAP replay. On-device latency and cross-session accuracy still need hardware measurements.

## Evaluate another collection

Supply a CSV manifest with the PCAP filename, numeric reference target, and experiment group. Use the same group for captures that must stay together, such as captures from one collection session when evaluating across sessions. Keep the target units consistent across rows.

```csv
capture,target,group
sample-a.pcap,18.2,session-a
sample-b.pcap,23.8,session-b
```

```bash
python src/main.py --data-dir captures --manifest labels.csv --folds 2
```

With a manifest, entire groups are held out together and the default task is regression. For repeated discrete levels use `--task levels` and include every level in the training groups of every fold. The bundled files use filename-derived nominal levels `0, 10, 20, 30, 40`. Use independently measured volumetric water content for continuous moisture estimation.

## Bundled-capture results

The default five-fold run decoded 9,440 CSI packets, selected 7,144 non-QoS data frames, and used 7,109 of them in 708 windows. The table counts correct level predictions across 50 held-out recordings. Regression controls are mapped to the nearest nominal level for this comparison.

| Input and estimator | Stratified | Buffered |
| --- | ---: | ---: |
| Time only, diagnostic control | 49 | 45 |
| Thesis amplitude cascade + Pearson + raw relative phase, XGBoost regression | 36 | 25 |
| Raw amplitude and relative phase, weighted kernel | 40 | 33 |
| Filtered amplitude and raw relative phase, weighted kernel | 42 | 34 |
| Both phase summaries and filtered amplitude, uniform kernel | 41 | 35 |
| Both phase summaries and filtered amplitude, weighted kernel | 42 | 34 |
| Same rolling features, XGBoost classification | 40 | 37 |
| **Joint model, all usable windows** | **40** | **38** |
| Joint model, first usable window only | 38 | 34 |

The joint model recognized 3 of 10 buffered recordings at level 30. Across individual windows it recognized 426 of 708 in that split. The time-only score shows strong confounding from sequential collection. These are exploratory results on the same session used for development.

### Sampling checks for the next collection

The median gap between usable frames within a capture was 2 seconds. A typical 20-second window contained only 10 frames. At the same nominal level, median RSSI changed from −34 dBm in `v3_6.pcap` to −52 dBm in `v3_7.pcap` and stayed there for the next two recordings. The buffered joint model assigned all three of these weaker recordings to level 40. The files alone cannot establish why the signal changed.

1. Prepare separate soil samples at each level and shuffle their measurement order within each session. Measure reference water content for every sample.
2. Fix the antenna and sample positions. Repeat a reference sample throughout each session and log any changes in the radio setup. Compare the current packet rate with a higher rate at the same window duration.
3. Reserve an entire new session for evaluation. Use the manifest group to keep its captures together and compare the CSI predictions with the time-only control.

### Earlier regression controls

The default run also reports the original regression metrics, using unrounded predictions and MAE in nominal-label units.

| Model or control | MAE | R² |
| --- | ---: | ---: |
| Training median | 12.000 | 0.0000 |
| Capture time only | 0.200 | 0.9900 |
| RSSI Ridge | 9.982 | 0.3574 |
| Raw CSI amplitude Ridge | 6.757 | 0.6496 |
| Raw CSI amplitude XGBoost | 7.155 | 0.6093 |
| Adaptive amplitude cascade XGBoost | 7.361 | 0.5711 |
| Amplitude cascade + Pearson XGBoost | 7.276 | 0.5739 |
| Amplitude cascade + Pearson + raw relative phase XGBoost | 4.768 | 0.7972 |
| Amplitude cascade + Pearson + filtered relative phase XGBoost | 5.294 | 0.7742 |

The packet format and carrier ordering follow the [Nexmon CSI documentation](https://github.com/seemoo-lab/nexmon_csi#faq) and its [FFT plotting code](https://github.com/seemoo-lab/nexmon_csi/blob/master/utils/matlab/plotcsi.m).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
