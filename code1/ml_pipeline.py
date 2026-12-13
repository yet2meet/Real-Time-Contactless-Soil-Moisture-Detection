"""Evaluate fixed baselines on held-out captures or experimental groups."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


def capture_splits(targets, groups, folds, nominal_levels):
    if nominal_levels:
        _, counts = np.unique(targets, return_counts=True)
        if counts.size < 2 or counts.min() < folds:
            raise ValueError(f"nominal evaluation requires at least two levels and {folds} captures per level")
        return StratifiedKFold(folds, shuffle=True, random_state=42).split(targets, targets)
    if np.unique(groups).size < folds:
        raise ValueError(f"grouped evaluation requires at least {folds} distinct manifest groups")
    return GroupKFold(folds).split(targets, groups=groups)


def evaluate(examples, folds, nominal_levels):
    targets = np.array([example.target for example in examples])
    times = np.array([example.quality["first_packet_unix"] for example in examples])
    groups = np.array([example.group for example in examples])
    windows = np.vstack([example.features for example in examples])
    owners = np.repeat(np.arange(len(examples)), [len(example.features) for example in examples])
    prediction_rows = [{} for _ in examples]

    for fold, (train, test) in enumerate(capture_splits(targets, groups, folds, nominal_levels), 1):
        train_windows = np.isin(owners, train)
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

        for name, features, model in (
            ("rssi_ridge", windows[:, :1], make_pipeline(StandardScaler(), Ridge(alpha=10))),
            ("csi_ridge", windows[:, 1:], make_pipeline(StandardScaler(), Ridge(alpha=10))),
            ("csi_xgboost", windows[:, 1:], XGBRegressor(
                n_estimators=150, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=42, n_jobs=1,
            )),
        ):
            model.fit(features[train_windows], targets[owners[train_windows]])
            test_windows = np.isin(owners, test)
            predictions = model.predict(features[test_windows])
            for idx in test:
                prediction_rows[idx][name] = float(np.median(predictions[owners[test_windows] == idx]))

    metrics = {}
    for name in ("train_median", "time_only", "rssi_ridge", "csi_ridge", "csi_xgboost"):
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
    return metrics, prediction_rows
