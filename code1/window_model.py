"""Small-sample model for completed CSI windows and portable NumPy export."""

import json
from dataclasses import dataclass

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from xgboost import Booster, XGBClassifier, XGBRegressor

from noise_analyzer import calculate_carrier_sensitivity


@dataclass
class WindowModel:
    mean: np.ndarray
    scale: np.ndarray
    reference: np.ndarray
    coefficients: np.ndarray
    levels: np.ndarray
    intercept: float
    booster: Booster | None

    @classmethod
    def fit(cls, windows, targets, owners, *, classification, weighted=True, with_tree=True):
        # Each recording has equal total weight even when packet rates differ.
        files, first, inverse, counts = np.unique(
            owners, return_index=True, return_inverse=True, return_counts=True,
        )
        capture_targets = targets[first]
        sample_weight = 1.0 / counts[inverse]
        sample_weight /= sample_weight.mean()
        scaler = StandardScaler().fit(windows, sample_weight=sample_weight)
        active = scaler.var_ > 1e-12
        scale = np.zeros(windows.shape[1])
        sensitivity = np.ones(active.sum())
        if active.any():
            if weighted:
                medians = np.vstack([np.median(windows[owners == idx], axis=0) for idx in files])
                weights = calculate_carrier_sensitivity(medians[:, active], capture_targets)
                # Shrink noisy small-sample correlations halfway towards uniform.
                sensitivity = 0.5 + 0.5 * len(weights) * weights
            scale[active] = np.sqrt(sensitivity) / scaler.scale_[active]
        # Use only active dimensions to set the RBF bandwidth.
        scale /= np.sqrt(max(1, int(active.sum())))
        reference = (windows - scaler.mean_) * scale
        levels = np.unique(capture_targets) if classification else np.empty(0)
        if classification:
            intercept = 0.0
            response = (targets[:, None] == levels).astype(float)
        else:
            intercept = float(capture_targets.mean())
            response = (targets - intercept)[:, None]
        model = KernelRidge(alpha=0.1, kernel="rbf", gamma=1.0)
        model.fit(reference, response, sample_weight=sample_weight)
        booster = None
        if with_tree and active.any() and np.ptp(capture_targets) > 0:
            estimator = XGBClassifier if classification else XGBRegressor
            tree = estimator(
                n_estimators=80, max_depth=3, learning_rate=0.1,
                subsample=0.8, colsample_bynode=0.8, feature_weights=sensitivity,
                tree_method="hist", random_state=42, n_jobs=2,
            )
            labels = np.searchsorted(levels, targets) if classification else targets
            tree.fit(windows[:, active], labels, sample_weight=sample_weight)
            booster = tree.get_booster()
        return cls(scaler.mean_, scale, reference, model.dual_coef_, levels, intercept, booster)

    def kernel_scores(self, windows):
        transformed = (windows - self.mean) * self.scale
        return rbf_kernel(transformed, self.reference, gamma=1.0) @ self.coefficients + self.intercept

    def component_scores(self, windows):
        kernel = self.kernel_scores(windows)
        if self.booster is None:
            return kernel, kernel, kernel
        tree = self.booster.inplace_predict(windows[:, self.scale > 0])
        if self.levels.size:
            if self.levels.size == 2:
                tree = np.column_stack((1 - tree, tree))
            # Put both votes on the same scale. Zero evidence leaves the tree vote alone.
            positive = np.maximum(kernel, 0)
            total = positive.sum(axis=1, keepdims=True)
            vote = np.divide(positive, total, out=tree.astype(float), where=total > 0)
        else:
            tree = tree[:, None]
            vote = kernel
        return kernel, tree, (vote + tree) / 2

    def scores(self, windows):
        return self.component_scores(windows)[2]

    def predict(self, scores):
        if self.levels.size:
            return self.levels[np.argmax(scores, axis=-1)]
        return scores[..., 0]

    def save(self, path, radio, window_seconds, min_packets):
        metadata = {
            "version": 1, "radio": radio, "window_seconds": window_seconds,
            "min_packets": min_packets, "task": "levels" if self.levels.size else "regression",
        }
        raw = self.booster.save_raw(raw_format="ubj") if self.booster is not None else b""
        np.savez_compressed(
            path, metadata=json.dumps(metadata), mean=self.mean, scale=self.scale,
            reference=self.reference, coefficients=self.coefficients,
            levels=self.levels, intercept=self.intercept, booster=np.frombuffer(raw, dtype=np.uint8),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            if metadata["version"] != 1:
                raise ValueError("incompatible window model version")
            raw = data["booster"]
            booster = None
            if raw.size:
                booster = Booster(params={"nthread": 1})
                booster.load_model(bytearray(raw))
            model = cls(
                data["mean"], data["scale"], data["reference"], data["coefficients"],
                data["levels"], data["intercept"].item(), booster,
            )
        return model, metadata
