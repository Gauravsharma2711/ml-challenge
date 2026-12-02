#!/usr/bin/env python
"""Verify the Factory Doctor Round 1 organizer inputs without modifying them.

Read-only: every file is opened for reading only; nothing is moved, rewritten or
reserialized. The starter notebook is parsed (JSON + Python AST) but never executed.
No model is trained and no performance metric is computed.

Usage:
    .venv/Scripts/python.exe scripts/verify_inputs.py [--data-dir PATH] [--batch-rows N]

Data directory precedence: --data-dir > $FACTORY_DOCTOR_DATA_DIR > repo .env > ./raw/factory_doctor_round1

Outputs (machine-neutral; the absolute data path is not written):
    reports/input_manifest.json      byte size + SHA-256 per input file
    reports/setup_verification.json  every check with expected / observed / status
    reports/setup_verification.md    readable summary

Exit code: 0 if every required check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import sys
import traceback
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor.paths import ENV_VAR, resolve_data_dir  # noqa: E402

EXPECTED = json.loads((REPO_ROOT / "configs" / "expected_inputs.json").read_text(encoding="utf-8"))
FILES = EXPECTED["files"]
LABELS = EXPECTED["labels"]
STRING_COLS = {"id": str, "bearing_model": str}


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.lines: list[str] = []

    def add(self, name: str, ok: bool, expected=None, observed=None, required: bool = True, detail: str = "") -> bool:
        status = "PASS" if ok else ("FAIL" if required else "WARN")
        self.checks.append({"check": name, "status": status, "required": required,
                            "expected": _jsonable(expected), "observed": _jsonable(observed), "detail": detail})
        if not ok:
            print(f"{status} {name}: expected={expected!r} observed={observed!r} {detail}".rstrip())
        return ok

    def info(self, name: str, observed, detail: str = "") -> None:
        self.checks.append({"check": name, "status": "INFO", "required": False,
                            "expected": None, "observed": _jsonable(observed), "detail": detail})

    def headline(self, ok: bool, text: str) -> None:
        line = f"{'PASS' if ok else 'FAIL'} {text}"
        self.lines.append(line)
        print(line)

    @property
    def failures(self) -> list[dict]:
        return [c for c in self.checks if c["status"] == "FAIL"]


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_failure(rep: Report, name: str, exc: BaseException) -> None:
    rep.add(f"{name}: load", False, expected="loads", observed=f"{type(exc).__name__}: {exc}",
            detail=traceback.format_exc(limit=3))
    rep.headline(False, f"{name}: load failed ({type(exc).__name__}: {exc})")


# ----------------------------------------------------------------------------- text / notebook
def check_problem_statement(rep: Report, path: Path) -> None:
    name = "PROBLEM_STATEMENT.md"
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")  # strict: any invalid byte raises
    except Exception as exc:  # noqa: BLE001
        return load_failure(rep, name, exc)
    ok = rep.add(f"{name}: bytes read", len(raw) == FILES[name]["bytes"], FILES[name]["bytes"], len(raw))
    ok &= rep.add(f"{name}: strict UTF-8 decode", True, "valid UTF-8", f"{len(text)} characters")
    rep.info(f"{name}: lines", text.count("\n") + (0 if text.endswith("\n") else 1))
    rep.headline(ok, f"{name}: complete text read ({len(raw)} bytes, {len(text)} chars)")


def check_notebook(rep: Report, path: Path) -> None:
    name = "starter_notebook.ipynb"
    exp = FILES[name]
    try:
        raw = path.read_bytes()
        nb = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return load_failure(rep, name, exc)
    ok = rep.add(f"{name}: bytes", len(raw) == exp["bytes"], exp["bytes"], len(raw))
    nbf = f"{nb.get('nbformat')}.{nb.get('nbformat_minor')}"
    ok &= rep.add(f"{name}: nbformat", nbf == exp["nbformat"], exp["nbformat"], nbf)
    cells = nb.get("cells", [])
    ok &= rep.add(f"{name}: cell count", len(cells) == exp["cells"], exp["cells"], len(cells))
    code = [c for c in cells if c.get("cell_type") == "code"]
    ok &= rep.add(f"{name}: code cell count", len(code) == exp["code_cells"], exp["code_cells"], len(code))
    parsed = 0
    for i, c in enumerate(code):
        src = c.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        try:
            ast.parse(src, filename=f"{name}[code {i}]")
            parsed += 1
        except SyntaxError as exc:
            rep.add(f"{name}: code cell {i} AST parse", False, "valid Python", f"SyntaxError: {exc}")
            ok = False
    ok &= rep.add(f"{name}: code cells statically parsed", parsed == len(code), len(code), parsed)
    rep.info(f"{name}: execution", "skipped", "Parsing is not execution; no cell was run.")
    rep.headline(ok, f"{name}: {len(cells)} cells; {parsed} code cells parsed; execution skipped")


# ----------------------------------------------------------------------------- CSVs
def read_csv(path: Path) -> pd.DataFrame:
    # IDs and bearing models as strings; only truly empty fields count as missing
    # (so a bearing model literally named e.g. "NA" is not mistaken for missing).
    return pd.read_csv(path, dtype=STRING_COLS, keep_default_na=False, na_values=[""])


def check_frame_basics(rep: Report, name: str, df: pd.DataFrame, raw_bytes: int) -> bool:
    exp = FILES[name]
    ok = rep.add(f"{name}: bytes", raw_bytes == exp["bytes"], exp["bytes"], raw_bytes)
    ok &= rep.add(f"{name}: columns (exact, ordered)", list(df.columns) == exp["columns"], exp["columns"], list(df.columns))
    ok &= rep.add(f"{name}: shape", list(df.shape) == exp["shape"], exp["shape"], list(df.shape))
    n_missing = int(df.isna().sum().sum())
    ok &= rep.add(f"{name}: missing values", n_missing == 0, 0, n_missing,
                  detail=str({k: int(v) for k, v in df.isna().sum().items() if v}) if n_missing else "")
    for col in ("id", "bearing_model"):
        if col in df.columns:
            ok &= rep.add(f"{name}: {col} read as string", pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object,
                          "string", str(df[col].dtype))
    return ok


def check_numeric(rep: Report, name: str, df: pd.DataFrame, cols: list[str]) -> bool:
    ok = True
    for col in cols:
        if col not in df.columns:
            continue
        is_num = pd.api.types.is_numeric_dtype(df[col])
        ok &= rep.add(f"{name}: {col} numeric dtype", is_num, "numeric", str(df[col].dtype))
        if is_num:
            n_nonfinite = int((~np.isfinite(df[col].to_numpy(dtype=np.float64))).sum())
            ok &= rep.add(f"{name}: {col} finite", n_nonfinite == 0, 0, n_nonfinite)
            rep.info(f"{name}: {col} range", [float(df[col].min()), float(df[col].max())])
    return ok


def check_categories(rep: Report, name: str, df: pd.DataFrame) -> bool:
    ok = True
    for col, allowed in (("machine_type", EXPECTED["machine_types"]), ("sensor_mount", EXPECTED["sensor_mounts"]),
                         ("label", LABELS)):
        if col in df.columns:
            bad = sorted(set(df[col].unique()) - set(allowed))
            ok &= rep.add(f"{name}: {col} values allowed", not bad, allowed, bad or "all allowed")
            rep.info(f"{name}: {col} counts", df[col].value_counts().to_dict())
    return ok


def check_csvs(rep: Report, d: Path) -> dict:
    frames: dict[str, pd.DataFrame] = {}
    num_cols = EXPECTED["numeric_columns"]

    # bearings
    name = "bearings.csv"
    try:
        b = read_csv(d / name)
        ok = check_frame_basics(rep, name, b, (d / name).stat().st_size)
        ok &= check_numeric(rep, name, b, EXPECTED["bearing_numeric_columns"])
        dup = int(b["bearing_model"].duplicated().sum())
        ok &= rep.add(f"{name}: bearing_model unique", dup == 0, 0, dup)
        rep.info(f"{name}: bearing_model values", b["bearing_model"].tolist())
        rep.headline(ok, f"{name}: {tuple(b.shape)}")
        frames[name] = b
    except Exception as exc:  # noqa: BLE001
        load_failure(rep, name, exc)

    for name in ("train_machines.csv", "test_machines.csv"):
        try:
            df = read_csv(d / name)
            ok = check_frame_basics(rep, name, df, (d / name).stat().st_size)
            ok &= check_numeric(rep, name, df, num_cols)
            ok &= check_categories(rep, name, df)
            dup = int(df["id"].duplicated().sum())
            ok &= rep.add(f"{name}: id unique", dup == 0, 0, dup)
            if name == "train_machines.csv":
                counts = {k: int(v) for k, v in df["label"].value_counts().items()}
                ok &= rep.add(f"{name}: label counts", counts == EXPECTED["class_counts"], EXPECTED["class_counts"], counts)
            if "bearings.csv" in frames:
                ok &= check_bearing_lookup(rep, name, df, frames["bearings.csv"])
            rep.headline(ok, f"{name}: {tuple(df.shape)}")
            frames[name] = df
        except Exception as exc:  # noqa: BLE001
            load_failure(rep, name, exc)

    if {"train_machines.csv", "test_machines.csv"} <= frames.keys():
        overlap = len(set(frames["train_machines.csv"]["id"]) & set(frames["test_machines.csv"]["id"]))
        rep.add("train/test id disjoint", overlap == 0, 0, overlap)

    name = "sample_submission.csv"
    try:
        s = read_csv(d / name)
        ok = check_frame_basics(rep, name, s, (d / name).stat().st_size)
        bad = sorted(set(s["label"].unique()) - set(LABELS))
        ok &= rep.add(f"{name}: label values allowed", not bad, LABELS, bad or "all allowed")
        rep.info(f"{name}: label counts", s["label"].value_counts().to_dict(),
                 "Placeholder labels only; NOT test ground truth.")
        order_ok = False
        if "test_machines.csv" in frames:
            t_ids = frames["test_machines.csv"]["id"].to_numpy()
            s_ids = s["id"].to_numpy()
            order_ok = len(t_ids) == len(s_ids) and bool((t_ids == s_ids).all())
            first_mismatch = None
            if not order_ok and len(t_ids) == len(s_ids):
                first_mismatch = int(np.argmax(t_ids != s_ids))
            ok &= rep.add(f"{name}: ids equal test ids in order", order_ok, "identical sequence",
                          "identical" if order_ok else f"mismatch (first index {first_mismatch})")
        else:
            ok &= rep.add(f"{name}: ids equal test ids in order", False, "test_machines.csv loaded", "unavailable")
        rep.headline(ok, f"{name}: {tuple(s.shape)}" + ("; test ID order matches" if order_ok else ""))
        frames[name] = s
    except Exception as exc:  # noqa: BLE001
        load_failure(rep, name, exc)
    return frames


def check_bearing_lookup(rep: Report, name: str, df: pd.DataFrame, b: pd.DataFrame) -> bool:
    unresolved = sorted(set(df["bearing_model"]) - set(b["bearing_model"]))
    ok = rep.add(f"{name}: all bearing_model resolve", not unresolved, "all resolve", unresolved or "all resolve")
    try:
        left = df[["id", "bearing_model"]].reset_index(names="_row")
        merged = left.merge(b, on="bearing_model", how="left", validate="many_to_one", sort=False)
        order_kept = len(merged) == len(df) and bool((merged["_row"].to_numpy() == np.arange(len(df))).all())
        ok &= rep.add(f"{name}: bearing lookup many-to-one, order-preserving", order_kept,
                      f"{len(df)} rows in original order", f"{len(merged)} rows, order {'kept' if order_kept else 'CHANGED'}")
        n_unmatched = int(merged[EXPECTED["bearing_numeric_columns"]].isna().any(axis=1).sum())
        ok &= rep.add(f"{name}: bearing lookup no unmatched rows", n_unmatched == 0, 0, n_unmatched)
    except Exception as exc:  # noqa: BLE001
        ok &= rep.add(f"{name}: bearing lookup many-to-one", False, "valid many-to-one merge", f"{type(exc).__name__}: {exc}")
    return ok


# ----------------------------------------------------------------------------- NPY
def scan_npy(rep: Report, d: Path, name: str, expected_rows: int | None, batch_rows: int):
    exp = FILES[name]
    path = d / name
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        load_failure(rep, name, exc)
        return None
    size = path.stat().st_size
    ok = rep.add(f"{name}: bytes", size == exp["bytes"], exp["bytes"], size)
    ok &= rep.add(f"{name}: shape", list(arr.shape) == exp["shape"], exp["shape"], list(arr.shape))
    ok &= rep.add(f"{name}: dtype", str(arr.dtype) == exp["dtype"], exp["dtype"], str(arr.dtype))
    if expected_rows is not None:
        ok &= rep.add(f"{name}: rows match CSV rows", arr.shape[0] == expected_rows, expected_rows, arr.shape[0])
    if arr.ndim != 2:
        rep.headline(False, f"{name}: unexpected ndim {arr.ndim}")
        return None

    n = arr.shape[0]
    nonfinite_rows = constant_rows = 0
    nonfinite_elems = 0
    scanned = 0
    gmin, gmax = np.inf, -np.inf
    gsum = 0.0
    row_hashes: list[bytes] = []
    for start in range(0, n, batch_rows):
        block16 = np.asarray(arr[start:start + batch_rows])        # copy of float16 source rows (file untouched)
        block = block16.astype(np.float32)                          # statistics in float32
        finite = np.isfinite(block)
        nonfinite_elems += int((~finite).sum())
        nonfinite_rows += int((~finite.all(axis=1)).sum())
        constant_rows += int((block.max(axis=1) == block.min(axis=1)).sum())
        fin_vals = block[finite]
        if fin_vals.size:
            gmin = min(gmin, float(fin_vals.min()))
            gmax = max(gmax, float(fin_vals.max()))
            gsum += float(fin_vals.astype(np.float64).sum())
        scanned += block.size
        # exact duplicate detection on the original float16 bytes
        contiguous = np.ascontiguousarray(block16)
        row_hashes.extend(hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in contiguous)
    total = int(np.prod(arr.shape))
    ok &= rep.add(f"{name}: all elements scanned", scanned == total, total, scanned)
    ok &= rep.add(f"{name}: finite values", nonfinite_elems == 0, 0, nonfinite_elems,
                  detail=f"rows affected: {nonfinite_rows}" if nonfinite_elems else "")
    ok &= rep.add(f"{name}: non-constant signals", constant_rows == 0, 0, constant_rows)
    dup_within = len(row_hashes) - len(set(row_hashes))
    ok &= rep.add(f"{name}: no exact duplicate rows within file", dup_within == 0, 0, dup_within)
    rep.info(f"{name}: float32 global stats", {"min": gmin, "max": gmax, "mean": gsum / max(scanned, 1)})
    rep.headline(ok, f"{name}: {tuple(arr.shape)}, {arr.dtype}; all values scanned")
    del arr
    return set(row_hashes)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help=f"Input directory (overrides ${ENV_VAR})")
    ap.add_argument("--batch-rows", type=int, default=1000, help="Rows per NPY scan batch (default 1000)")
    ap.add_argument("--reports-dir", default=str(REPO_ROOT / "reports"))
    args = ap.parse_args()

    data_dir, source = resolve_data_dir(args.data_dir)
    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    rep = Report()
    started = datetime.now().astimezone()
    print(f"Data directory source: {source}")

    if not data_dir.is_dir():
        rep.add("data directory exists", False, "existing directory", f"not found (source={source})")
        rep.headline(False, f"data directory not found (source={source}); set --data-dir or ${ENV_VAR}")
    else:
        # manifest: size + SHA-256 of every complete input file
        manifest = {"generated_at": started.isoformat(timespec="seconds"), "algorithm": "sha256", "files": {}}
        for fname in FILES:
            p = data_dir / fname
            if not p.is_file():
                rep.add(f"{fname}: present", False, "present", "missing")
                continue
            manifest["files"][fname] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        manifest_body = json.dumps(manifest["files"], sort_keys=True).encode()
        manifest["manifest_hash"] = hashlib.sha256(manifest_body).hexdigest()
        (reports / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        check_problem_statement(rep, data_dir / "PROBLEM_STATEMENT.md")
        check_notebook(rep, data_dir / "starter_notebook.ipynb")
        frames = check_csvs(rep, data_dir)
        tr_rows = len(frames["train_machines.csv"]) if "train_machines.csv" in frames else None
        te_rows = len(frames["test_machines.csv"]) if "test_machines.csv" in frames else None
        h_tr = scan_npy(rep, data_dir, "train_vibration.npy", tr_rows, args.batch_rows)
        h_te = scan_npy(rep, data_dir, "test_vibration.npy", te_rows, args.batch_rows)
        if h_tr is not None and h_te is not None:
            cross = len(h_tr & h_te)
            rep.add("train/test: no exact duplicate signals across splits", cross == 0, 0, cross)
        rep.info("row alignment", "positional",
                 "CSV row i is paired with NPY row i by specification. Row-count equality does NOT independently "
                 "prove semantic alignment (NPY files carry no IDs). Original row order preserved.")
        rep.info("leakage scope", "exact-duplicate only",
                 "Duplicate checks cover byte-identical signals only; they do not prove absence of all leakage "
                 "(near-duplicates, shared machines, metadata leaks are not tested).")

    errors = rep.failures
    finished = datetime.now().astimezone()
    import scipy, sklearn, matplotlib  # noqa: E401  (versions only)
    result = {
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "data_dir_source": source,
        "data_dir_name": data_dir.name,
        "required_errors": len(errors),
        "result": "PASS" if not errors else "FAIL",
        "model_metrics": {"accuracy": "NOT RUN", "macro_f1": "NOT RUN"},
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        },
        "summary_lines": rep.lines,
        "checks": rep.checks,
    }
    (reports / "setup_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    md = ["# Setup input verification", "",
          f"- Run: {result['started_at']} → {result['finished_at']}",
          f"- Data dir source: `{source}` (folder name `{data_dir.name}`; absolute path intentionally not recorded)",
          f"- Result: **{result['result']}** — required verification errors: {len(errors)}",
          f"- Environment: Python {result['environment']['python']} on {result['environment']['platform']}", "",
          "```", *rep.lines, f"Required verification errors: {len(errors)}",
          "Accuracy: NOT RUN", "Macro-F1: NOT RUN", "```", ""]
    if errors:
        md += ["## Failed checks", ""] + [f"- {c['check']}: expected `{c['expected']}`, observed `{c['observed']}`"
                                          for c in errors] + [""]
    md += ["## Notes", "",
           "- Notebook was parsed (JSON + AST), not executed.",
           "- `sample_submission.csv` labels are placeholders, not test ground truth.",
           "- CSV↔NPY pairing is positional per the specification; count checks do not prove semantic alignment.",
           "- Exact-duplicate checks do not prove absence of all leakage.",
           "- Full per-check detail: `reports/setup_verification.json`; checksums: `reports/input_manifest.json`.", ""]
    (reports / "setup_verification.md").write_text("\n".join(md), encoding="utf-8")

    print(f"Required verification errors: {len(errors)}")
    print("Accuracy: NOT RUN")
    print("Macro-F1: NOT RUN")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
