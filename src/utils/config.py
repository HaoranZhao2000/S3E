"""YAML configuration loading and merging utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f) or {}


def merge_configs(base: dict, override: dict) -> dict:
    """Deep-merge two config dicts, with `override` taking precedence."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_experiment_config(
    experiment_path: str | Path,
    models_path: str | Path | None = None,
    datasets_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load an experiment config and resolve model/dataset references."""
    config = load_config(experiment_path)

    if models_path:
        models_cfg = load_config(models_path)
        # Resolve model names to full definitions
        if "models" in config:
            resolved = []
            for model_ref in config["models"]:
                if isinstance(model_ref, str):
                    for model_def in models_cfg.get("models", []):
                        if model_def["name"] == model_ref:
                            resolved.append(model_def)
                            break
                else:
                    resolved.append(model_ref)
            config["models"] = resolved

    if datasets_path:
        datasets_cfg = load_config(datasets_path)
        if "datasets" in config:
            resolved = []
            for ds_ref in config["datasets"]:
                if isinstance(ds_ref, str):
                    for ds_def in datasets_cfg.get("datasets", []):
                        if ds_def["name"] == ds_ref:
                            resolved.append(ds_def)
                            break
                else:
                    resolved.append(ds_ref)
            config["datasets"] = resolved

    return config
