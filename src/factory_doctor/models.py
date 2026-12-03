"""Model wrappers whose learned preprocessing is fitted inside each training fold.

GroupNormalizedHGB: at fit time it learns, from the training rows only, the median of selected
amplitude features per (machine_type x sensor_mount) group. It appends log(value / group median)
columns and fits a HistGradientBoostingClassifier. At predict time it applies the stored training
medians, so validation rows never contribute to the statistics. The harness builds a fresh
instance per fold, so the statistics are refit on every training fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier

MACHINE_COLS = ["pump", "fan", "compressor", "conveyor_motor"]


class GroupNormalizedHGB(ClassifierMixin, BaseEstimator):
    def __init__(self, value_cols=("rms",), eps=1e-6, min_group_rows=50, hgb_params=None):
        self.value_cols = value_cols
        self.eps = eps
        self.min_group_rows = min_group_rows
        self.hgb_params = hgb_params

    def _groups(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in MACHINE_COLS + ["motor_base", *self.value_cols] if c not in X.columns]
        if missing:
            raise ValueError(f"GroupNormalizedHGB needs columns {missing}")
        mt = X[MACHINE_COLS].to_numpy().argmax(axis=1)
        return mt * 2 + X["motor_base"].to_numpy().astype(int)

    def _augment(self, X: pd.DataFrame) -> pd.DataFrame:
        g = self._groups(X)
        out = X.copy()
        for c in self.value_cols:
            med = np.array([self.medians_[c].get(int(k), self.global_median_[c]) for k in g])
            out[f"gn_{c}"] = np.log((X[c].to_numpy() + self.eps) / (med + self.eps))
        return out

    def fit(self, X: pd.DataFrame, y):
        g = self._groups(X)
        self.medians_, self.global_median_ = {}, {}
        for c in self.value_cols:
            v = X[c].to_numpy()
            self.global_median_[c] = float(np.median(v))
            self.medians_[c] = {int(k): float(np.median(v[g == k])) for k in np.unique(g)
                                if (g == k).sum() >= self.min_group_rows}
        self.model_ = HistGradientBoostingClassifier(**(self.hgb_params or {}))
        self.model_.fit(self._augment(X), y)
        self.classes_ = self.model_.classes_
        self.n_iter_ = self.model_.n_iter_
        self.do_early_stopping_ = self.model_.do_early_stopping_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self._augment(X))

    def predict(self, X):
        return self.model_.predict(self._augment(X))


class HealthyReferenceHGB(ClassifierMixin, BaseEstimator):
    """Improvement cycle 1, E1: load-aware healthy-reference amplitude residuals.

    At fit time, from the training rows labelled ``reference_label`` only, it fits per value column an
    ordinary least-squares reference
        log(v + eps) ~ one-hot(machine_type x sensor_mount) + covariates
    (covariates from: load_pct, log_rpm, log_power_kw). It appends ``hr_<v> = log(v + eps) - reference``
    and fits a HistGradientBoostingClassifier on the augmented table. Absolute amplitudes stay in X.
    Predict applies the stored coefficients, so validation rows never enter the reference.
    """

    COVARIATES = ("load_pct", "log_rpm", "log_power_kw")

    def __init__(self, value_cols=("os_amp_o1x", "os_amp_o2x", "os_amp_o3x", "rms"),
                 covariates=("load_pct", "log_rpm", "log_power_kw"), reference_label="healthy",
                 eps=1e-6, min_group_rows=150, hgb_params=None):
        self.value_cols = value_cols
        self.covariates = covariates
        self.reference_label = reference_label
        self.eps = eps
        self.min_group_rows = min_group_rows
        self.hgb_params = hgb_params

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in MACHINE_COLS + ["motor_base", "load_pct", "rpm", "power_kw", *self.value_cols]
                   if c not in X.columns]
        if missing:
            raise ValueError(f"HealthyReferenceHGB needs columns {missing}")
        unknown = set(self.covariates) - set(self.COVARIATES)
        if unknown:
            raise ValueError(f"unknown covariates {sorted(unknown)}")
        mt = X[MACHINE_COLS].to_numpy().argmax(axis=1)
        g = mt * 2 + X["motor_base"].to_numpy().astype(int)
        cols = [(g == k).astype(np.float64) for k in range(2 * len(MACHINE_COLS))]
        cov = {"load_pct": X["load_pct"].to_numpy(np.float64), "log_rpm": np.log(X["rpm"].to_numpy(np.float64)),
               "log_power_kw": np.log(X["power_kw"].to_numpy(np.float64))}
        cols += [cov[c] for c in self.covariates]
        return np.column_stack(cols), g

    def _augment(self, X: pd.DataFrame) -> pd.DataFrame:
        D, _ = self._design(X)
        out = X.copy()
        for c in self.value_cols:
            out[f"hr_{c}"] = np.log(X[c].to_numpy(np.float64) + self.eps) - D @ self.coef_[c]
        if not np.isfinite(out[[f"hr_{c}" for c in self.value_cols]].to_numpy()).all():
            raise ValueError("non-finite healthy-reference residuals")
        return out

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        y = np.asarray(y)
        D, g = self._design(X)
        ref = y == self.reference_label
        if sample_weight is not None:
            ref &= np.asarray(sample_weight) > 0          # zero-weighted (suspected) rows never shape the reference
        counts = {int(k): int((ref & (g == k)).sum()) for k in range(2 * len(MACHINE_COLS))}
        if min(counts.values()) < self.min_group_rows:
            raise ValueError(f"reference group too small: {counts} (min_group_rows={self.min_group_rows})")
        self.reference_group_rows_ = counts
        self.coef_ = {c: np.linalg.lstsq(D[ref], np.log(X[c].to_numpy(np.float64)[ref] + self.eps), rcond=None)[0]
                      for c in self.value_cols}
        self.model_ = HistGradientBoostingClassifier(**(self.hgb_params or {}))
        self.model_.fit(self._augment(X), y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        self.n_iter_ = self.model_.n_iter_
        self.do_early_stopping_ = self.model_.do_early_stopping_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self._augment(X))

    def predict(self, X):
        return self.model_.predict(self._augment(X))
