"""Phase 4 combination and decision rules. Pure functions over aligned probability matrices.

Every matrix is (n_rows, 5) in CLASS_ORDER. Every "fit_*" function sees only the rows it is
given; the caller (scripts/evaluate_phase4.py) passes inner-OOF rows from the outer-training
partition only.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .data import CLASS_ORDER

LABELS = np.array(CLASS_ORDER)
EPS = 1e-12


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=list(CLASS_ORDER), average="macro", zero_division=0))


def argmax_labels(P: np.ndarray, class_weights: np.ndarray | None = None) -> np.ndarray:
    """Exactly one allowed label per row: argmax_c(w_c * p_c). Ties go to the first class in contract order."""
    S = P if class_weights is None else P * np.asarray(class_weights)[None, :]
    return LABELS[np.argmax(S, axis=1)]


def blend(Ps: list[np.ndarray], weights) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if (w < 0).any() or not np.isclose(w.sum(), 1.0):
        raise ValueError(f"blend weights must be nonnegative and sum to 1, got {w}")
    out = sum(wi * P for wi, P in zip(w, Ps))
    return out / out.sum(axis=1, keepdims=True)


def simplex_grid(k: int, step: float) -> list[tuple[float, ...]]:
    n = round(1 / step)
    return [tuple(c / n for c in combo) for combo in itertools.product(range(n + 1), repeat=k) if sum(combo) == n]


def fit_blend_weights(Ps: list[np.ndarray], y, step: float = 0.25) -> dict:
    """Pick the grid weights maximizing macro-F1 on the given rows; ties go to the most even weights."""
    best = None
    for w in simplex_grid(len(Ps), step):
        s = macro_f1(y, argmax_labels(blend(Ps, w)))
        key = (round(s, 12), -float(np.var(w)))
        if best is None or key > best[0]:
            best = (key, w, s)
    return {"weights": list(best[1]), "fit_macro_f1": best[2]}


def fit_class_weights(P: np.ndarray, y, grid=(0.8, 0.9, 1.0, 1.1, 1.25), ref: str = "healthy",
                      passes: int = 2) -> dict:
    """Coordinate ascent on macro-F1 over positive per-class weights; reference class fixed at 1."""
    w = np.ones(len(CLASS_ORDER))
    ref_i = CLASS_ORDER.index(ref)
    best = macro_f1(y, argmax_labels(P, w))
    for _ in range(passes):
        for i in range(len(CLASS_ORDER)):
            if i == ref_i:
                continue
            for g in grid:
                trial = w.copy()
                trial[i] = g
                s = macro_f1(y, argmax_labels(P, trial))
                if s > best + 1e-12:          # strict improvement only; ties keep the current weight
                    best, w = s, trial
    return {"class_weights": dict(zip(CLASS_ORDER, w.tolist())), "fit_macro_f1": best}


def log_loss(P: np.ndarray, y) -> float:
    idx = np.array([CLASS_ORDER.index(v) for v in y])
    return float(-np.mean(np.log(np.clip(P[np.arange(len(idx)), idx], EPS, 1.0))))


def brier(P: np.ndarray, y) -> float:
    """Mean over rows of sum_c (p_c - 1[y = c])^2, range [0, 2]."""
    Y = (LABELS[None, :] == np.asarray(y)[:, None]).astype(np.float64)
    return float(((P - Y) ** 2).sum(axis=1).mean())


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    L = np.log(np.clip(P, EPS, 1.0)) / T
    L -= L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_temperature(P: np.ndarray, y, bounds=(0.25, 4.0)) -> dict:
    r = minimize_scalar(lambda t: log_loss(apply_temperature(P, t), y), bounds=bounds, method="bounded")
    return {"temperature": float(r.x), "fit_log_loss": float(r.fun)}


def stack_features(Ps: list[np.ndarray]) -> np.ndarray:
    return np.hstack([np.log(np.clip(P, EPS, 1.0)) for P in Ps])


def fit_stacker(Ps: list[np.ndarray], y, C: float = 1.0) -> LogisticRegression:
    m = LogisticRegression(C=C, max_iter=2000)
    m.fit(stack_features(Ps), y)
    return m


def stacker_proba(m: LogisticRegression, Ps: list[np.ndarray]) -> np.ndarray:
    P = m.predict_proba(stack_features(Ps))
    return P[:, [list(m.classes_).index(c) for c in CLASS_ORDER]]
