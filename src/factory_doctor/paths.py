"""Data-directory resolution shared by scripts.

Precedence: explicit argument (e.g. --data-dir) > FACTORY_DOCTOR_DATA_DIR env var
> FACTORY_DOCTOR_DATA_DIR in a git-ignored .env at the repo root > ./raw/factory_doctor_round1.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "FACTORY_DOCTOR_DATA_DIR"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "raw" / "factory_doctor_round1"


def _from_dotenv(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == ENV_VAR and value.strip():
            return value.strip().strip('"').strip("'")
    return None


def resolve_data_dir(cli_value: str | None = None) -> tuple[Path, str]:
    """Return (data_dir, source) without touching any file inside it."""
    if cli_value:
        return Path(cli_value).expanduser(), "cli"
    if os.environ.get(ENV_VAR):
        return Path(os.environ[ENV_VAR]).expanduser(), "env"
    dotenv = _from_dotenv(REPO_ROOT / ".env")
    if dotenv:
        return Path(dotenv).expanduser(), "dotenv"
    return DEFAULT_DATA_DIR, "default"
