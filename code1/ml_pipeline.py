"""Evaluate fixed baselines on held-out captures or experimental groups."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from data_pipeline import ADJACENT_BINS
from noise_analyzer import calculate_carrier_sensitivity
from pcap_parser import OCCUPIED_BINS


def capture_splits(targets, groups, folds, nominal_levels):
    if nominal_levels:
        _, counts = np.unique(targets, return_counts=True)
        if counts.size < 2 or counts.min() < folds:
            raise ValueError(f"nominal evaluation requires at least two levels and {folds} captures per level")
        return StratifiedKFold(folds, shuffle=True, random_state=42).split(targets, targets)
    if np.unique(groups).size < folds:
        raise ValueError(f"grouped evaluation requires at least {folds} distinct manifest groups")
    return GroupKFold(folds).split(targets, groups=groups)


def _predict_xgboost(train, targets, test, weights=None):
    active = np.std(train, axis=0) > 1e-6
    if not active.any():
        return np.full(len(test), np.median(targets))
    model = XGBRegressor(
        n_estimators=150, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bynode=0.8, tree_method="hist",
        feature_weights=None if weights is None else np.maximum(weights[active], 1e-8),
        random_state=42, n_jobs=1,
    )
    model.fit(train[:, active], targets)
    return model.predict(test[:, active])


def evaluate(examples, folds, nominal_levels):
    targets = np.array([example.target for example in examples])
    times = np.array([example.quality["first_packet_unix"] for example in examples])
    groups = np.array([example.group for example in examples])
    windows = np.vstack([example.features for example in examples])
    denoised = np.vstack([example.filtered_amplitude for example in examples])
    amp_raw_phase = np.column_stack((denoised, np.vstack([example.raw_phase for example in examples])))
    amp_phase = np.column_stack((denoised, np.vstack([example.filtered_phase for example in examples])))
    capture_amplitude = np.vstack([
        np.median(example.filtered_amplitude[:, :len(OCCUPIED_BINS)], axis=0) for example in examples
    ])
    owners = np.repeat(np.arange(len(examples)), [len(example.features) for example in examples])
    prediction_rows = [{} for _ in examples]
    fold_weights = []

    for fold, (train, test) in enumerate(capture_splits(targets, groups, folds, nominal_levels), 1):
        train_windows = np.isin(owners, train)
        test_windows = np.isin(owners, test)
        train_targets = targets[owners[train_windows]]
        test_owners = owners[test_windows]
        time_reference = times[train].min()
        hours = ((times - time_reference) / 3600).reshape(-1, 1)
        time_control = DecisionTreeRegressor(max_depth=4, random_state=42)
        time_control.fit(hours[train], targets[train])
        time_predictions = time_control.predict(hours[test])
        for idx, predicted_time in zip(test, time_predictions):
            example = examples[idx]
            prediction_rows[idx] = {
                "capture": example.name,
                "group": example.group,
                "fold": fold,
                "target": example.target,
                "train_median": float(np.median(targets[train])),
                "time_only": float(predicted_time),
            }

        # One observation per training capture gives every capture equal influence.
        carrier_weights = calculate_carrier_sensitivity(capture_amplitude[train], targets[train])
        fold_weights.append({"fold": fold, "weights": carrier_weights.tolist()})
        amp_weights = np.tile(carrier_weights, 2)
        pair_weights = ((carrier_weights[:-1] + carrier_weights[1:]) / 2)[ADJACENT_BINS]
        amp_phase_weights = np.r_[amp_weights, np.tile(pair_weights, 2)]
        window_predictions = {}
        for name, features in (("rssi_ridge", windows[:, :1]), ("csi_ridge", windows[:, 1:])):
            ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
            ridge.fit(features[train_windows], train_targets)
            window_predictions[name] = ridge.predict(features[test_windows])
        for name, features, weights in (
            ("csi_xgboost", windows[:, 1:], None),
            ("csi_cascade_xgboost", denoised, None),
            ("csi_thesis_xgboost", denoised, amp_weights),
            ("csi_thesis_raw_phase_xgboost", amp_raw_phase, amp_phase_weights),
            ("csi_thesis_phase_xgboost", amp_phase, amp_phase_weights),
        ):
            window_predictions[name] = _predict_xgboost(
                features[train_windows], train_targets, features[test_windows], weights,
            )
        for name, predictions in window_predictions.items():
            for idx in test:
                prediction_rows[idx][name] = float(np.median(predictions[test_owners == idx]))

    metrics = {}
    for name in ("train_median", "time_only", *window_predictions):
        predicted = [row[name] for row in prediction_rows]
        metrics[name] = {
            "mae": float(mean_absolute_error(targets, predicted)),
            "r2": float(r2_score(targets, predicted)) if np.ptp(targets) > 0 else None,
        }
        if nominal_levels:
            errors = np.abs(targets - predicted)
            metrics[name]["mae_by_level"] = {
                f"{level:g}": float(errors[targets == level].mean()) for level in np.unique(targets)
            }
    return metrics, prediction_rows, fold_weights
