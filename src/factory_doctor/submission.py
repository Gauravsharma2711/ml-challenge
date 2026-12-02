"""Submission-format validation (format only; says nothing about prediction quality)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import CLASS_ORDER

EXPECTED_COLUMNS = ["id", "label"]
EXPECTED_ROWS = 10000


def validate_submission(path: str | Path, test_ids: list[str] | pd.Series, require_order: bool = True) -> list[str]:
    """Return a list of human-readable errors; an empty list means the file is valid."""
    errors: list[str] = []
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    except Exception as exc:  # noqa: BLE001
        return [f"could not read CSV: {type(exc).__name__}: {exc}"]
    if list(df.columns) != EXPECTED_COLUMNS:
        errors.append(f"columns must be exactly {EXPECTED_COLUMNS} in that order; got {list(df.columns)}")
        if not set(EXPECTED_COLUMNS) <= set(df.columns):
            return errors
    test_ids = pd.Series(list(test_ids), dtype=str)
    if len(df) != EXPECTED_ROWS:
        errors.append(f"expected {EXPECTED_ROWS} rows, got {len(df)}")
    n_missing = int(df[EXPECTED_COLUMNS].isna().sum().sum())
    if n_missing:
        errors.append(f"{n_missing} missing values")
    dup = df["id"][df["id"].duplicated()].unique().tolist()
    if dup:
        errors.append(f"{len(dup)} duplicated ids (e.g. {dup[:3]})")
    ids, expected = set(df["id"].dropna()), set(test_ids)
    if expected - ids:
        errors.append(f"{len(expected - ids)} test ids missing (e.g. {sorted(expected - ids)[:3]})")
    if ids - expected:
        errors.append(f"{len(ids - expected)} ids not in the test set (e.g. {sorted(ids - expected)[:3]})")
    bad = sorted(set(df["label"].dropna()) - set(CLASS_ORDER))
    if bad:
        errors.append(f"invalid labels {bad[:5]}; allowed {list(CLASS_ORDER)}")
    if require_order and not errors and not (df["id"].to_numpy() == test_ids.to_numpy()).all():
        errors.append("ids are not in canonical test_machines.csv order")
    return errors
