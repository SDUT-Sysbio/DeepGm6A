"""Shared paths and import checks for the Arabidopsis revision notebooks.

The checked-in example contains portable paths. Machine-specific paths belong
in configs/arabidopsis.local.json, or in the file named by DEEPGM6A_CONFIG.
Loading configuration does not import PyTorch or initialize CUDA.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType


PATH_KEYS = ("reference_dir", "mature_dir", "homology_dir", "work_dir")
CONFIG_KEYS = set(PATH_KEYS) | {"mmseqs_bin", "mmseqs_threads"}


def _read_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a JSON object: {path}")
    unexpected = set(config) - CONFIG_KEYS
    if unexpected:
        raise ValueError(f"Unknown configuration keys in {path}: {sorted(unexpected)}")
    return config


def _resolve_path(value: str, repo_root: Path, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty path string.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else repo_root / path).resolve()


def load_revision_config(repo_root: str | Path) -> dict:
    """Read portable defaults, then one optional machine-local override file.

    Relative paths, including DEEPGM6A_CONFIG, are relative to the repository
    root. Input paths are not required to exist until the notebook uses them.
    """
    repo_root = Path(repo_root).expanduser().resolve()
    if not (repo_root / "deepgm6a").is_dir():
        raise FileNotFoundError(f"No deepgm6a package directory in {repo_root}")
    example = repo_root / "configs" / "arabidopsis.example.json"
    if not example.is_file():
        raise FileNotFoundError(f"Missing portable configuration: {example}")
    config = _read_config(example)

    configured = os.environ.get("DEEPGM6A_CONFIG")
    override = (
        _resolve_path(configured, repo_root, "DEEPGM6A_CONFIG")
        if configured
        else repo_root / "configs" / "arabidopsis.local.json"
    )
    if configured and not override.is_file():
        raise FileNotFoundError(f"DEEPGM6A_CONFIG does not exist: {override}")
    if override.is_file():
        config.update(_read_config(override))
    missing = CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")

    paths = {"REPO_ROOT": repo_root}
    for key in PATH_KEYS:
        paths[key.upper()] = _resolve_path(config[key], repo_root, key)
    executable = config["mmseqs_bin"]
    if not isinstance(executable, str) or not executable.strip():
        raise ValueError("mmseqs_bin must be an executable name or path.")
    paths["MMSEQS_BIN"] = (
        str(_resolve_path(executable, repo_root, "mmseqs_bin"))
        if "/" in executable or "\\" in executable
        else executable
    )
    threads = config["mmseqs_threads"]
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("mmseqs_threads must be a positive integer.")
    paths["MMSEQS_THREADS"] = threads
    return paths


def _check_loaded_modules(package_dir: Path) -> None:
    for name, module in tuple(sys.modules.items()):
        if name != "deepgm6a" and not name.startswith("deepgm6a."):
            continue
        location = getattr(module, "__file__", None)
        if location is None or not Path(location).resolve().is_relative_to(package_dir):
            raise RuntimeError(
                f"{name} is already loaded from {location!r}, outside {package_dir}. "
                "Restart the kernel and run this notebook from the beginning."
            )


def import_project_package(repo_root: str | Path) -> ModuleType:
    """Import the package in this checkout, rejecting a stale kernel import."""
    repo_root = Path(repo_root).expanduser().resolve()
    package_dir = repo_root / "deepgm6a"
    if not (package_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"Missing package initializer: {package_dir}")
    _check_loaded_modules(package_dir)
    repo_string = str(repo_root)
    sys.path[:] = [entry for entry in sys.path if entry != repo_string]
    sys.path.insert(0, repo_string)
    importlib.invalidate_caches()
    package = importlib.import_module("deepgm6a")
    _check_loaded_modules(package_dir)
    return package
