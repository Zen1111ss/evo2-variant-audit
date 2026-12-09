"""Record what produced a result: code version, GPU, package versions, time."""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


def run_info() -> dict:
    info = {
        "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "host": platform.node(),
        "packages": {p: _version(p) for p in ("torch", "evo2", "vtx", "flash-attn", "transformer-engine")},
    }
    try:
        import torch

        if torch.cuda.is_available():
            i = torch.cuda.current_device()
            info["gpu"] = torch.cuda.get_device_name(i)
            info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(i)))
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1)
    except ImportError:
        pass
    return info


def write_json(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    return path
