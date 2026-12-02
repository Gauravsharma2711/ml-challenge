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
