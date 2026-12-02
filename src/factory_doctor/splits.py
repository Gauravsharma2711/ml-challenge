"""Deterministic split generation shared by scripts/make_splits.py and scripts/verify_splits.py."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "validation.json"
ASSIGNMENT_COLUMNS = ["id", "row_index", "partition", "fold"]


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exact_duplicate_groups(signals: np.ndarray, batch_rows: int = 1000) -> list[list[int]]:
    """Groups (size >= 2) of row_index values whose float16 bytes are byte-identical."""
    seen: dict[bytes, list[int]] = {}
    n = signals.shape[0]
    for start in range(0, n, batch_rows):
        block = np.ascontiguousarray(signals[start:start + batch_rows])
        for offset, row in enumerate(block):
            key = hashlib.blake2b(row.tobytes(), digest_size=16).digest()
            seen.setdefault(key, []).append(start + offset)
    return [g for g in seen.values() if len(g) > 1]


def build_assignments(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return id,row_index,partition,fold in original row order; fold is '' for the holdout."""
    meta = meta.sort_values("row_index")
    rows = meta["row_index"].to_numpy()
    y = meta[cfg["stratify_on"]].to_numpy()
    h = cfg["holdout"]
    dev_rows, hold_rows = train_test_split(
        rows, test_size=h["test_size"], stratify=y if h["stratify"] else None, random_state=h["random_state"])
    dev_rows = np.sort(dev_rows)
    cv = cfg["development"]["cv"]
    skf = StratifiedKFold(n_splits=cv["n_splits"], shuffle=cv["shuffle"], random_state=cv["random_state"])
    y_by_row = pd.Series(y, index=rows)
    fold = pd.Series(-1, index=rows, dtype=np.int64)
    for k, (_, va) in enumerate(skf.split(dev_rows, y_by_row.loc[dev_rows].to_numpy())):
        fold.loc[dev_rows[va]] = k
    is_hold = np.isin(rows, hold_rows)
    out = pd.DataFrame({"id": meta["id"].to_numpy(), "row_index": rows})
    out["partition"] = np.where(is_hold, h["partition_name"], cfg["development"]["partition_name"])
    out["fold"] = ["" if hh else str(int(f)) for hh, f in zip(is_hold, fold.to_numpy())]
    return out[ASSIGNMENT_COLUMNS].reset_index(drop=True)


def assignments_bytes(assign: pd.DataFrame) -> bytes:
    """Canonical CSV bytes (UTF-8, LF) so the checksum is platform-independent."""
    buf = io.StringIO()
    assign.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_assignments(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"id": str, "partition": str, "fold": str}, keep_default_na=False)
