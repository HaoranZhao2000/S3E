"""Utilities for extracting, storing, and loading layerwise hidden states."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


@dataclass
class LayerwiseStates:
    """Container for hidden states across layers.

    Attributes:
        states: dict mapping layer index to numpy array of shape (n_tokens, hidden_dim).
        model_name: name of the model that produced these states.
        metadata: optional extra information (e.g., input text, sample id).
    """

    states: dict[int, np.ndarray]
    model_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_layers(self) -> int:
        return len(self.states)

    @property
    def layer_indices(self) -> list[int]:
        return sorted(self.states.keys())

    def get_layer(self, idx: int) -> np.ndarray:
        """Get hidden states for a specific layer."""
        return self.states[idx]

    def get_mean_pooled(self, idx: int) -> np.ndarray:
        """Get mean-pooled representation for a layer, shape (hidden_dim,)."""
        return self.states[idx].mean(axis=0)


def hidden_state_max_tokens() -> int | None:
    """Return an optional token cap for hidden-state indicators."""
    value = os.environ.get("S3E_MAX_HIDDEN_TOKENS", "").strip()
    if not value:
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def subsample_hidden_state_tokens(tensor: Any, max_tokens: int | None = None) -> Any:
    """Deterministically subsample token dimension before CPU-heavy metrics."""
    if max_tokens is None:
        max_tokens = hidden_state_max_tokens()
    if max_tokens is None:
        return tensor

    if torch is not None and isinstance(tensor, torch.Tensor):
        if tensor.ndim < 2:
            return tensor
        seq_dim = 1 if tensor.ndim >= 3 else 0
        seq_len = int(tensor.shape[seq_dim])
        if seq_len <= max_tokens:
            return tensor
        indices = torch.linspace(
            0,
            seq_len - 1,
            steps=max_tokens,
            device=tensor.device,
        ).round().long()
        return tensor.index_select(seq_dim, indices)

    if isinstance(tensor, np.ndarray):
        if tensor.ndim < 2:
            return tensor
        seq_dim = 1 if tensor.ndim >= 3 else 0
        seq_len = int(tensor.shape[seq_dim])
        if seq_len <= max_tokens:
            return tensor
        indices = np.rint(np.linspace(0, seq_len - 1, num=max_tokens)).astype(int)
        return np.take(tensor, indices, axis=seq_dim)

    return tensor


def save_states(states: LayerwiseStates, path: str | Path) -> None:
    """Save layerwise states to a .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {f"layer_{k}": v for k, v in states.states.items()}
    save_dict["_meta_model_name"] = np.array([states.model_name])
    np.savez_compressed(path, **save_dict)


def load_states(path: str | Path) -> LayerwiseStates:
    """Load layerwise states from a .npz file."""
    data = np.load(path, allow_pickle=True)
    model_name = str(data["_meta_model_name"][0]) if "_meta_model_name" in data else ""
    layer_states = {}
    for key in data.files:
        if key.startswith("layer_"):
            idx = int(key.split("_")[1])
            layer_states[idx] = data[key]
    return LayerwiseStates(states=layer_states, model_name=model_name)


def extract_hidden_states_from_output(
    model_output: Any,
    layer_indices: list[int] | None = None,
) -> dict[int, np.ndarray]:
    """Extract hidden states from a HuggingFace model output.

    Args:
        model_output: output from model(..., output_hidden_states=True).
        layer_indices: specific layers to extract. None = all layers.

    Returns:
        Dict mapping layer index to numpy array.
    """
    hidden_states = model_output.hidden_states
    if layer_indices is None:
        layer_indices = list(range(len(hidden_states)))

    result = {}
    for idx in layer_indices:
        # hidden_states[idx] shape: (batch, seq_len, hidden_dim)
        tensor = hidden_states[idx]
        tensor = subsample_hidden_state_tokens(tensor)
        if torch is not None and isinstance(tensor, torch.Tensor):
            # NumPy does not reliably support bfloat16 tensors; cast to float32
            # before converting so white-box indicators can run across modern VLMs.
            tensor = tensor.detach()
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.to(torch.float32)
            tensor = tensor.cpu().numpy()
        # Squeeze batch dim if batch_size == 1
        if tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        result[idx] = tensor
    return result
