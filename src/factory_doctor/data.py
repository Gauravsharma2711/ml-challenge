"""Order-preserving, read-only data access for Factory Doctor.

Guarantees
- ``row_index`` is assigned from the original CSV row position *before* any transformation, and
  is the only key used to fetch signal rows (CSV row i <-> NPY row i, per the organizer spec).
- ``id`` and ``bearing_model`` are read as strings.
- Bearing metadata is joined many-to-one with an explicit original-order check; duplicate
  reference keys or unmatched bearings raise ``DataIntegrityError``.
- Signals are memory-mapped float16 (files are never written); calculations get float32 copies.
- ``id``, ``row_index``, ``label`` and split columns are never returned as feature columns.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .paths import resolve_data_dir

CLASS_ORDER: tuple[str, ...] = ("healthy", "imbalance", "misalignment", "bearing_fault", "looseness")
BEARING_ORDER_COLUMNS: tuple[str, ...] = ("bpfo_order", "bpfi_order", "bsf_order", "ftf_order")
NON_FEATURE_COLUMNS: frozenset[str] = frozenset({"id", "row_index", "label", "partition", "fold"})
STRING_DTYPES = {"id": str, "bearing_model": str}
SIGNAL_LENGTH = 2048
SAMPLE_RATE_HZ = 2048

_SPLIT_FILES = {
    "train": ("train_machines.csv", "train_vibration.npy"),
    "test": ("test_machines.csv", "test_vibration.npy"),
}


class DataIntegrityError(ValueError):
    """Raised when an input violates an alignment or reference-integrity guarantee."""


def _read_csv(path: Path) -> pd.DataFrame:
    # Only empty fields are missing, so a bearing model literally named "NA" stays a string.
    return pd.read_csv(path, dtype=STRING_DTYPES, keep_default_na=False, na_values=[""])


def load_machines(split: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Read train/test machine metadata with ``row_index`` = original CSV row position."""
    if split not in _SPLIT_FILES:
        raise ValueError(f"split must be one of {sorted(_SPLIT_FILES)}, got {split!r}")
    d, _ = resolve_data_dir(str(data_dir) if data_dir else None)
    df = _read_csv(d / _SPLIT_FILES[split][0])
    df.insert(0, "row_index", np.arange(len(df), dtype=np.int64))
    if df["id"].duplicated().any():
        raise DataIntegrityError(f"{split}: duplicate ids: {df.loc[df['id'].duplicated(), 'id'].head().tolist()}")
    return df


def load_bearings(data_dir: str | Path | None = None) -> pd.DataFrame:
    d, _ = resolve_data_dir(str(data_dir) if data_dir else None)
    b = _read_csv(d / "bearings.csv")
    validate_bearings(b)
    return b


def validate_bearings(bearings: pd.DataFrame) -> None:
    missing = [c for c in ("bearing_model", *BEARING_ORDER_COLUMNS) if c not in bearings.columns]
    if missing:
        raise DataIntegrityError(f"bearings: missing columns {missing}")
    dup = bearings["bearing_model"][bearings["bearing_model"].duplicated(keep=False)]
    if len(dup):
        raise DataIntegrityError(f"bearings: duplicate bearing_model keys {sorted(set(dup))}")
    if bearings[list(BEARING_ORDER_COLUMNS)].isna().any().any():
        raise DataIntegrityError("bearings: missing fault-order values")


def join_bearings(machines: pd.DataFrame, bearings: pd.DataFrame) -> pd.DataFrame:
    """Left-join bearing fault orders onto ``machines`` preserving its row order exactly.

    Works on any subset or permutation of a machines frame: the output has the same index,
    the same ``row_index`` sequence, and one row per input row.
    """
    validate_bearings(bearings)
    unmatched = sorted(set(machines["bearing_model"]) - set(bearings["bearing_model"]))
    if unmatched:
        raise DataIntegrityError(f"unmatched bearing_model values (not in bearings.csv): {unmatched}")
    before_rows = machines["row_index"].to_numpy().copy()
    merged = machines.merge(bearings, on="bearing_model", how="left", validate="many_to_one", sort=False)
    merged.index = machines.index
    if len(merged) != len(machines) or not np.array_equal(merged["row_index"].to_numpy(), before_rows):
        raise DataIntegrityError("bearing join changed row count or order")
    if merged[list(BEARING_ORDER_COLUMNS)].isna().any().any():
        raise DataIntegrityError("bearing join produced missing fault orders")
    return merged


def open_signals(split: str, data_dir: str | Path | None = None, expected_rows: int | None = None) -> np.memmap:
    """Read-only memory map of the float16 signal array (never loaded or modified wholesale)."""
    d, _ = resolve_data_dir(str(data_dir) if data_dir else None)
    arr = np.load(d / _SPLIT_FILES[split][1], mmap_mode="r", allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] != SIGNAL_LENGTH or arr.dtype != np.float16:
        raise DataIntegrityError(f"{split}: unexpected signal array {arr.shape} {arr.dtype}")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise DataIntegrityError(f"{split}: {arr.shape[0]} signal rows vs {expected_rows} CSV rows")
    return arr


def get_signals(signals: np.ndarray, row_index) -> np.ndarray:
    """float32 copy of the signal rows at the given original row positions (order kept)."""
    idx = np.asarray(row_index, dtype=np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= signals.shape[0]):
        raise IndexError("row_index out of range for signal array")
    return np.asarray(signals[idx], dtype=np.float32)


def iter_signal_batches(signals: np.ndarray, row_index=None, batch_rows: int = 1000) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(row_index_batch, float32_signals)`` in bounded batches, in the given order."""
    idx = np.arange(signals.shape[0]) if row_index is None else np.asarray(row_index, dtype=np.int64)
    for start in range(0, len(idx), batch_rows):
        b = idx[start:start + batch_rows]
        yield b, get_signals(signals, b)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Metadata columns allowed as model inputs (identifiers, labels and split columns excluded)."""
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]


@dataclass
class Dataset:
    meta: pd.DataFrame          # row_index, id, metadata, bearing orders[, label]
    signals: np.ndarray         # read-only float16 memmap; index with meta.row_index

    def signals_for(self, rows: pd.DataFrame | None = None) -> np.ndarray:
        rows = self.meta if rows is None else rows
        return get_signals(self.signals, rows["row_index"].to_numpy())


def load_dataset(split: str, data_dir: str | Path | None = None) -> Dataset:
    meta = join_bearings(load_machines(split, data_dir), load_bearings(data_dir))
    return Dataset(meta=meta, signals=open_signals(split, data_dir, expected_rows=len(meta)))
