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
from window_model import WindowModel


def capture_splits(targets, groups, folds, nominal_levels):
    if nominal_levels:
        _, counts = np.unique(targets, return_counts=True)
        if counts.size < 2 or counts.min() < folds:
            raise ValueError(f"nominal evaluation requires at least two levels and {folds} captures per level")
        return StratifiedKFold(folds, shuffle=True, random_state=42).split(targets, targets)
    if np.unique(groups).size < folds:
        raise ValueError(f"grouped evaluation requires at least {folds} distinct manifest groups")
    return GroupKFold(folds).split(targets, groups=groups)


def buffered_splits(targets, times, folds):
    """Hold out contiguous blocks within each level and purge their neighbors."""
    levels, counts = np.unique(targets, return_counts=True)
    if len(levels) < 2 or counts.min() < folds:
        raise ValueError(f"buffered evaluation requires at least two levels and {folds} captures per level")
    ordered = np.argsort(times, kind="stable")
    blocks = [np.array_split(ordered[targets[ordered] == level], folds) for level in levels]
    for parts in zip(*blocks):
        test = np.concatenate(parts)
        held = np.isin(ordered, test)
        excluded = held.copy()
        excluded[1:] |= held[:-1]
        excluded[:-1] |= held[1:]
        train = ordered[~excluded]
        if np.unique(targets[train]).size != len(levels):
            raise ValueError("too few recordings to retain all levels after excluding adjacent captures")
        yield train, test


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


def fit_window_model(examples, classification):
    owners = np.repeat(np.arange(len(examples)), [len(item.rolling) for item in examples])
    targets = np.array([item.target for item in examples])
    return WindowModel.fit(
        np.vstack([item.rolling for item in examples]), targets[owners], owners, classification=classification,
    )


def evaluate(examples, folds, nominal_levels, *, buffered=False, classification=None):
    if classification is None:
        classification = nominal_levels
    targets = np.array([example.target for example in examples])
    times = np.array([example.quality["first_packet_unix"] for example in examples])
    groups = np.array([example.group for example in examples])
    windows = np.vstack([example.features for example in examples])
    denoised = np.vstack([example.filtered_amplitude for example in examples])
    raw_phase = np.vstack([example.raw_phase for example in examples])
    amp_raw_phase = np.column_stack((denoised, raw_phase))
    amp_phase = np.column_stack((denoised, np.vstack([example.filtered_phase for example in examples])))
    rolling = np.vstack([example.rolling for example in examples])
    raw_control = np.column_stack((windows[:, 1:], raw_phase))
    capture_amplitude = np.vstack([
        np.median(example.filtered_amplitude[:, :len(OCCUPIED_BINS)], axis=0) for example in examples
    ])
    owners = np.repeat(np.arange(len(examples)), [len(example.features) for example in examples])
    prediction_rows = [{} for _ in examples]
    fold_weights = []
    window_rows = []
    if buffered:
        splits = buffered_splits(targets, times, folds)
    else:
        splits = capture_splits(targets, groups, folds, nominal_levels)

    for fold, (train, test) in enumerate(splits, 1):
        if classification and not np.isin(targets[test], targets[train]).all():
            raise ValueError(f"fold {fold} has a test level missing from its training groups")
        train_windows = np.isin(owners, train)
        test_windows = np.isin(owners, test)
        train_targets = targets[owners[train_windows]]
        test_owners = owners[test_windows]
        time_reference = times[train].min()
        hours = ((times - time_reference) / 3600).reshape(-1, 1)
        time_control = DecisionTreeRegressor(max_depth=4, random_state=42)
        time_control.fit(hours[train], targets[train])
        time_predictions = time_control.predict(hours[test])
        train_median = float(np.median(targets[train]))
        for idx, predicted_time in zip(test, time_predictions):
            example = examples[idx]
            prediction_rows[idx] = {
                "capture": example.name,
                "group": example.group,
                "fold": fold,
                "target": example.target,
                "train_median": train_median,
                "time_only": float(predicted_time),
            }

        # One observation per training capture gives every capture equal influence.
        carrier_weights = calculate_carrier_sensitivity(capture_amplitude[train], targets[train])
        excluded = np.setdiff1d(np.arange(len(examples)), np.r_[train, test])
        fold_weights.append({
            "fold": fold, "weights": carrier_weights.tolist(),
            "excluded": [examples[i].name for i in excluded],
        })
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

        # Compare the same rolling inputs with one component removed at a time.
        for name, features, weighted in (
            ("raw_kernel", raw_control, True),
            ("cascade_kernel", rolling[:, :raw_control.shape[1]], True),
            ("joint_uniform_kernel", rolling, False),
        ):
            model = WindowModel.fit(
                features[train_windows], train_targets, owners[train_windows],
                classification=classification, weighted=weighted, with_tree=False,
            )
            scores = model.kernel_scores(features[test_windows])
            for idx in test:
                file_scores = scores[test_owners == idx]
                prediction_rows[idx][name] = float(model.predict(file_scores.mean(axis=0)))

        joint = WindowModel.fit(
            rolling[train_windows], train_targets, owners[train_windows], classification=classification,
        )
        kernel, tree, combined = joint.component_scores(rolling[test_windows])
        for idx in test:
            example = examples[idx]
            selected = test_owners == idx
            for name, scores in (("joint_pearson_kernel", kernel), ("joint_xgboost", tree), ("joint_model", combined)):
                prediction_rows[idx][name] = float(joint.predict(scores[selected].mean(axis=0)))
            values = joint.predict(combined[selected])
            prediction_rows[idx]["first_window"] = float(values[0])
            for start, value in zip(example.window_starts, values):
                window_rows.append({
                    "capture": example.name, "fold": fold, "first_packet_unix": float(start),
                    "target": example.target, "prediction": float(value),
                })

    return _summarize(prediction_rows, targets, classification), prediction_rows, fold_weights, window_rows


def _summarize(prediction_rows, targets, classification):
    metrics = {}
    levels = np.unique(targets)
    for name in prediction_rows[0]:
        if name in {"capture", "group", "fold", "target"}:
            continue
        predicted = np.array([row[name] for row in prediction_rows])
        metrics[name] = {
            "mae": float(mean_absolute_error(targets, predicted)),
            "r2": float(r2_score(targets, predicted)) if np.ptp(targets) > 0 else None,
        }
        if classification:
            assigned = np.argmin(np.abs(predicted[:, None] - levels), axis=1)
            confusion = np.zeros((levels.size, levels.size), dtype=int)
            np.add.at(confusion, (np.searchsorted(levels, targets), assigned), 1)
            metrics[name]["correct"] = int(np.trace(confusion))
            metrics[name]["level_mae"] = float(np.mean(np.abs(targets - levels[assigned])))
            metrics[name]["confusion"] = confusion.tolist()
            errors = np.abs(targets - predicted)
            metrics[name]["mae_by_level"] = {
                f"{level:g}": float(errors[targets == level].mean()) for level in levels
            }
    return metrics
