#!/usr/bin/env python
"""Record (and later re-check) SHA-256 hashes of the incumbent production pipeline before an experiment.

    .venv/Scripts/python.exe scripts/protect_incumbent.py            # write manifest + local backups (once)
    .venv/Scripts/python.exe scripts/protect_incumbent.py --check    # verify nothing protected has changed

Manifest: reports/dense_spectrum/incumbent_protection.json (kept apart from any candidate run directory).
Backups (git-ignored, under models/): the saved model, the validated submission and a `git archive` of the
protected commit, so the incumbent is recoverable even without network access. Writing refuses to overwrite an
existing manifest or backup, and refuses to run on a dirty working tree (the snapshot must equal a commit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from factory_doctor.features import cache_key  # noqa: E402

MANIFEST = REPO_ROOT / "reports" / "dense_spectrum" / "incumbent_protection.json"
BACKUP_DIR = REPO_ROOT / "models" / "backups" / "incumbent_p3-002"          # git-ignored (models/)
PROTECTED = [
    "submissions/factory_doctor_final-p3-002.csv",
    "models/phase05/final_model.joblib",
    "configs/final_pipeline.json",
    "configs/experiments/p3-002.json",
    "configs/experiments/i1-c0.json",
    "configs/evaluation.json",
    "requirements.txt",
    "requirements-e2.txt",
    "reports/input_manifest.json",
    "reports/splits/manifest.json",
    "reports/phase05/test_probabilities.csv",
    "reports/phase05/final_artifact_manifest.json",
    "reports/phase05/submission_validation.json",
    "reports/phase03/p3-002/oof_predictions.csv",
    "reports/phase03/p3-002/metrics.json",
    "reports/improvement_r1/i1-c0/oof_predictions.csv",
    "reports/improvement_r1/i1-c0/metrics.json",
    "scripts/train_final.py",
    "scripts/predict.py",
    "scripts/validate_submission.py",
    "scripts/run_experiment.py",
]
PROTECTED_GLOBS = ["src/factory_doctor/*.py"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def protected_files() -> list[str]:
    files = list(PROTECTED)
    for g in PROTECTED_GLOBS:
        files += sorted(p.relative_to(REPO_ROOT).as_posix() for p in REPO_ROOT.glob(g))
    return files


def incumbent_cache_key() -> str:
    cfg = json.loads((REPO_ROOT / "configs/final_pipeline.json").read_text(encoding="utf-8"))
    return cache_key(cfg["input_manifest_hash"], "train", cfg["features"])


def write() -> int:
    if MANIFEST.exists() or BACKUP_DIR.exists():
        print(f"refusing to overwrite {MANIFEST.relative_to(REPO_ROOT)} or {BACKUP_DIR.relative_to(REPO_ROOT)}")
        return 1
    files = protected_files()
    dirty = git("status", "--porcelain", "--", *files, "src", "scripts", "configs")
    dirty = [ln for ln in dirty.splitlines() if not ln.endswith("scripts/protect_incumbent.py")]
    if dirty:
        print("protected or source files differ from HEAD; commit or stash first so the snapshot equals a commit:",
              dirty)
        return 1
    commit = git("rev-parse", "HEAD")
    missing = [f for f in files if not (REPO_ROOT / f).exists()]
    if missing:
        print("missing protected files:", missing)
        return 1
    BACKUP_DIR.mkdir(parents=True)
    backups = {}
    for f in ("models/phase05/final_model.joblib", "submissions/factory_doctor_final-p3-002.csv"):
        dst = BACKUP_DIR / Path(f).name
        shutil.copy2(REPO_ROOT / f, dst)
        backups[f] = {"backup": dst.relative_to(REPO_ROOT).as_posix(), "sha256": sha(dst)}
    archive = BACKUP_DIR / f"source_{commit[:7]}.zip"
    git("archive", "--format=zip", "-o", str(archive), commit)
    backups["git_archive"] = {"backup": archive.relative_to(REPO_ROOT).as_posix(), "sha256": sha(archive),
                              "commit": commit}
    manifest = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "purpose": "incumbent protection before the dense-spectrum experiment; re-check with --check",
        "incumbent": {"name": "p3-002 (final pipeline; i1-c0 is its explicit-early-stopping restatement)",
                      "public_macro_f1": "0.9733 user-reported; link to the submission file not recorded in UPLOAD_RECORD.md (UNVERIFIED)",
                      "train": r".\.venv\Scripts\python.exe scripts\train_final.py full",
                      "predict": r".\.venv\Scripts\python.exe scripts\predict.py"},
        "git": {"commit": commit, "protected_and_source_files_equal_commit": True,
                "note": "only this new script was untracked when the manifest was written"},
        "incumbent_train_feature_cache_key": incumbent_cache_key(),
        "files": {f: sha(REPO_ROOT / f) for f in files},
        "backups": backups,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST.relative_to(REPO_ROOT)}: {len(files)} files, commit {commit[:7]}, backups in "
          f"{BACKUP_DIR.relative_to(REPO_ROOT)}")
    return 0


def check() -> int:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    changed = [f for f, h in m["files"].items() if not (REPO_ROOT / f).exists() or sha(REPO_ROOT / f) != h]
    bad_backups = [k for k, v in m["backups"].items()
                   if not (REPO_ROOT / v["backup"]).exists() or sha(REPO_ROOT / v["backup"]) != v["sha256"]]
    key_ok = incumbent_cache_key() == m["incumbent_train_feature_cache_key"]
    print(f"protected files unchanged: {len(m['files']) - len(changed)}/{len(m['files'])}"
          + (f" CHANGED: {changed}" if changed else ""))
    print(f"backups intact: {len(m['backups']) - len(bad_backups)}/{len(m['backups'])}"
          + (f" BAD: {bad_backups}" if bad_backups else ""))
    print(f"incumbent feature cache key unchanged: {key_ok}")
    return 0 if not changed and not bad_backups and key_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    return check() if ap.parse_args().check else write()


if __name__ == "__main__":
    sys.exit(main())
