"""Model registry: resolve model names to configured instances."""

from __future__ import annotations

import os
from typing import Any

from typing import TYPE_CHECKING

from src.models.base import BaseModel
from src.utils.config import load_config

if TYPE_CHECKING:
    from src.models.closed_model import ClosedModel
    from src.models.open_model import OpenModel


_REGISTRY: dict[str, dict[str, Any]] = {}

_API_KEY_ENV_VARS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "xai": "XAI_API_KEY",
}


def _load_api_keys_config(config_path: str = "configs/api_keys.yaml") -> dict[str, Any]:
    """Load optional API key config if present."""
    try:
        return load_config(config_path)
    except FileNotFoundError:
        return {}


def _resolve_api_key(provider: str, explicit_key: str | None = None) -> str | None:
    """Resolve an API key from explicit config, optional key file, or env vars."""
    if explicit_key:
        return explicit_key

    keys_cfg = _load_api_keys_config()
    if provider in keys_cfg and keys_cfg[provider]:
        return keys_cfg[provider]

    env_var = _API_KEY_ENV_VARS.get(provider)
    if env_var:
        return os.environ.get(env_var)
    return None


def register_from_config(config_path: str) -> None:
    """Populate the registry from a models.yaml config file."""
    cfg = load_config(config_path)
    for model_def in cfg.get("models", []):
        _REGISTRY[model_def["name"]] = model_def


def get_model(name: str, **overrides: Any) -> BaseModel:
    """Instantiate a model by name from the registry.

    Args:
        name: registered model name.
        **overrides: keyword args to override config values.

    Returns:
        Configured BaseModel instance (OpenModel or ClosedModel).
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"Model '{name}' not found in registry. "
            f"Available: {list(_REGISTRY.keys())}. "
            f"Call register_from_config() first."
        )

    cfg = {**_REGISTRY[name], **overrides}
    track = cfg.get("track", "whitebox")

    if track == "whitebox":
        from src.models.open_model import OpenModel
        return OpenModel(
            name=cfg["name"],
            family=cfg["family"],
            size=cfg["size"],
            hf_model_id=cfg["hf_model_id"],
            device=cfg.get("device", "auto"),
            dtype=cfg.get("dtype", "auto"),
            max_new_tokens=cfg.get("max_new_tokens", 128),
            prediction_mode=cfg.get("prediction_mode", "generate"),
        )
    else:
        from src.models.closed_model import ClosedModel
        return ClosedModel(
            name=cfg["name"],
            family=cfg["family"],
            size=cfg["size"],
            api_provider=cfg["api_provider"],
            model_id=cfg["model_id"],
            api_key=_resolve_api_key(cfg["api_provider"], cfg.get("api_key")),
            max_tokens=cfg.get("max_tokens", 64),
            temperature=cfg.get("temperature", 0.0),
            prediction_mode=cfg.get("prediction_mode", "generate"),
        )


def list_models(
    family: str | None = None,
    track: str | None = None,
) -> list[str]:
    """List registered model names, optionally filtered."""
    results = []
    for name, cfg in _REGISTRY.items():
        if family and cfg.get("family") != family:
            continue
        if track and cfg.get("track") != track:
            continue
        results.append(name)
    return results
