#!/usr/bin/env python3
"""Run E2B: task-aligned pairwise decision-state probe for S3E."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_s3e_sanity_checks import (  # noqa: E402
    as_bool,
    attach_resolved_image_paths,
    deterministic_stratified_sample,
    ensure_writable,
    load_image,
    load_jsonl,
    parse_ab_choice,
    read_config,
    write_csv,
    write_jsonl,
)
from run_s3e_e1_behavior_baseline import resolve_generative_model  # noqa: E402
from run_s3e_e2_behavior_latent_decoupling import (  # noqa: E402
    compression_row,
    cosine_distance,
    create_behavior_pair_labels,
    git_commit_hash,
    l2_distance,
    parse_layers,
    prompt_hash,
    validate_subset_behavior_alignment,
    write_json,
)
from run_s3e_e25_latent_signal_audit import centered_cosine_distance, token_id_for_label, tokenize_text  # noqa: E402


STRESS_CONDITIONS = {"stress_original", "stress_swapped"}
PAIR_LABEL_FIELDS = {
    "strict_correct": "strict_swap_robust_correct",
    "one_side_correct": "one_side_correct",
    "both_wrong": "both_wrong",
}


def progress_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "dry_run", False) and sys.stderr.isatty()


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "prompt_audit": output_dir / "prompt_audit.csv",
        "decision_vectors_metadata": output_dir / "decision_vectors_metadata.jsonl",
        "decision_vectors": output_dir / "decision_vectors.npy",
        "ab_logit_margins": output_dir / "ab_logit_margins.csv",
        "extraction_failures": output_dir / "extraction_failures.jsonl",
        "progress_log": output_dir / "e2b_progress.log",
        "latent_metric_by_site_layer_condition": output_dir / "latent_metric_by_site_layer_condition.csv",
        "stress_preserve_decision_gaps": output_dir / "stress_preserve_decision_gaps.csv",
        "correct_only_decision_instability": output_dir / "correct_only_decision_instability.csv",
        "behavior_group_comparison": output_dir / "behavior_group_comparison.csv",
        "source_breakdown": output_dir / "source_breakdown.csv",
        "stress_type_breakdown": output_dir / "stress_type_breakdown.csv",
        "report": output_dir / "e2b_pairwise_decision_probe_report.md",
        "metadata": output_dir / "run_metadata.json",
    }


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def append_progress(path: Path, phase: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [datetime.now(timezone.utc).isoformat(), f"status={phase}"]
    parts.extend(f"{key}={value}" for key, value in fields.items())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(" ".join(parts) + "\n")


def validate_cache_config(metadata_path: Path, expected_hash: str, config: dict[str, Any], *, overwrite: bool = False) -> None:
    if not metadata_path.exists():
        return
    if overwrite:
        return
    cache_cfg = config.get("cache", {}) or {}
    if not as_bool(cache_cfg.get("require_config_hash_match", True)):
        return
    rows = load_jsonl(metadata_path)
    hashes = {str(row.get("config_hash") or "") for row in rows if row.get("config_hash")}
    if hashes and hashes != {expected_hash}:
        message = f"E2B cache config hash mismatch: existing={sorted(hashes)} expected={expected_hash}"
        if as_bool(cache_cfg.get("fail_on_cache_config_mismatch", True)):
            raise ValueError(message)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_cached_extraction(paths: dict[str, Path]) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    required = [
        paths["decision_vectors"],
        paths["decision_vectors_metadata"],
        paths["ab_logit_margins"],
        paths["extraction_failures"],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot resume E2B postprocess; missing cached extraction files: "
            + ", ".join(missing)
        )
    vectors = np.load(paths["decision_vectors"], mmap_mode="r")
    metadata = load_jsonl(paths["decision_vectors_metadata"])
    logit_rows = read_csv_rows(paths["ab_logit_margins"])
    failures = load_jsonl(paths["extraction_failures"]) if paths["extraction_failures"].stat().st_size else []
    return vectors, metadata, logit_rows, failures


def write_extraction_sidecars(paths: dict[str, Path], audit_rows: list[dict[str, Any]], metadata: list[dict[str, Any]], failures: list[dict[str, Any]], logit_rows: list[dict[str, Any]]) -> None:
    write_csv(paths["prompt_audit"], audit_rows)
    write_jsonl(paths["decision_vectors_metadata"], metadata)
    write_jsonl(paths["extraction_failures"], failures)
    write_csv(paths["ab_logit_margins"], logit_rows)
    append_progress(
        paths["progress_log"],
        "extraction_sidecars_written",
        metadata_rows=len(metadata),
        failures=len(failures),
        logit_rows=len(logit_rows),
    )


def parse_csv_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def is_full_run(config: dict[str, Any]) -> bool:
    return as_bool(config.get("run", {}).get("full_subset", False))


def resolve_representation_sites(config: dict[str, Any], args: argparse.Namespace) -> list[str]:
    requested = parse_csv_list(getattr(args, "representation_sites", None))
    if requested:
        return requested
    run_cfg = config.get("run", {}) or {}
    if not is_full_run(config) and run_cfg.get("debug_representation_sites"):
        return [str(site) for site in run_cfg["debug_representation_sites"]]
    return [str(site) for site in config.get("representation_sites", ["pre_answer_token"])]


def resolve_layer_indices(config: dict[str, Any], args: argparse.Namespace) -> list[int] | None:
    if getattr(args, "layers", None):
        return parse_layers(args.layers)
    run_cfg = config.get("run", {}) or {}
    if not is_full_run(config) and run_cfg.get("debug_layers") is not None:
        return parse_layers(run_cfg.get("debug_layers"))
    return parse_layers(config.get("layers", "all"))


def choose_records(records: list[dict[str, Any]], labels: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    label_map = {row["subset_id"]: row for row in labels}
    enriched = [{**row, **label_map[row["subset_id"]]} for row in records if row.get("subset_id") in label_map]
    full_subset = args.full_subset or as_bool(config.get("run", {}).get("full_subset", False))
    debug_max = args.debug_max_samples
    if debug_max is None and not full_subset:
        value = config.get("run", {}).get("debug_max_samples")
        debug_max = int(value) if value is not None else None
    if full_subset or not debug_max:
        return enriched
    return deterministic_stratified_sample(enriched, int(debug_max), int(config.get("seed", 42)), ("source", "stress_type", "behavior_group"))


def caption_for(sample: dict[str, Any], caption_key: str) -> str:
    field = f"{caption_key}_caption"
    if caption_key == "random_negative":
        field = "random_negative_caption"
    return str(sample.get(field) or "").strip()


def build_pairwise_prompts(records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    prompt_cfg = config.get("prompt", {}) or {}
    template = str(prompt_cfg["template"])
    prompt_version = str(prompt_cfg.get("prompt_version", "ab_forced_choice_decision_v1"))
    rows: list[dict[str, Any]] = []
    for sample in records:
        for condition_name, condition_cfg in (config.get("conditions", {}) or {}).items():
            if condition_name == "random_pair" and not as_bool(condition_cfg.get("enabled", False)):
                continue
            caption_a_key = str(condition_cfg.get("caption_A"))
            caption_b_key = str(condition_cfg.get("caption_B"))
            caption_a = caption_for(sample, caption_a_key)
            caption_b = caption_for(sample, caption_b_key)
            if not caption_a or not caption_b:
                continue
            semantic_a = caption_a_key
            semantic_b = caption_b_key
            prompt = template.format(caption_A=caption_a, caption_B=caption_b)
            expected_choice = condition_cfg.get("expected_choice")
            rows.append(
                {
                    "subset_id": sample["subset_id"],
                    "original_sample_id": sample.get("original_sample_id"),
                    "source": sample.get("source"),
                    "stress_type": sample.get("stress_type"),
                    "behavior_group": sample.get("behavior_group"),
                    "strict_correct": sample.get("strict_swap_robust_correct"),
                    "one_side_correct": sample.get("one_side_correct"),
                    "both_wrong": sample.get("both_wrong"),
                    "image_id": sample.get("image_id"),
                    "image_path": sample.get("image_path"),
                    "condition_name": condition_name,
                    "caption_A": caption_a,
                    "caption_B": caption_b,
                    "semantic_label_A": semantic_a,
                    "semantic_label_B": semantic_b,
                    "expected_choice": expected_choice,
                    "expected_semantic_label": condition_cfg.get("expected_semantic_label"),
                    "treat_as_accuracy": as_bool(condition_cfg.get("treat_as_accuracy", expected_choice is not None)),
                    "prompt_text": prompt,
                    "prompt_version": prompt_version,
                    "prompt_hash": prompt_hash(prompt),
                    "positive_caption": sample.get("positive_caption"),
                    "stress_caption": sample.get("stress_caption"),
                    "preserve_caption": sample.get("preserve_caption"),
                }
            )
    return rows


def prompt_audit_rows(prompt_rows: list[dict[str, Any]], cfg_hash: str) -> list[dict[str, Any]]:
    rows = []
    for row in prompt_rows:
        rows.append(
            {
                "subset_id": row["subset_id"],
                "source": row.get("source"),
                "stress_type": row.get("stress_type"),
                "behavior_group": row.get("behavior_group"),
                "condition_name": row.get("condition_name"),
                "prompt_version": row.get("prompt_version"),
                "prompt_hash": row.get("prompt_hash"),
                "config_hash": cfg_hash,
                "caption_A_hash": prompt_hash(str(row.get("caption_A") or "")),
                "caption_B_hash": prompt_hash(str(row.get("caption_B") or "")),
                "semantic_label_A": row.get("semantic_label_A"),
                "semantic_label_B": row.get("semantic_label_B"),
                "expected_choice": row.get("expected_choice"),
                "treat_as_accuracy": row.get("treat_as_accuracy"),
                "image_id": row.get("image_id"),
                "image_path": row.get("image_path"),
            }
        )
    return rows


def get_layer_array(states: Any, layer_id: int) -> np.ndarray:
    return np.asarray(states.get_layer(layer_id), dtype=np.float32)


def pool_from_array(array: np.ndarray, site: str) -> np.ndarray:
    if array.ndim == 1:
        return array.astype(np.float32, copy=False)
    if site in {"final_prompt_token", "pre_answer_token", "generated_answer_token"}:
        return array[-1].astype(np.float32, copy=False)
    if site in {"mean_all_tokens", "mean_text_tokens"}:
        return array.mean(axis=0).astype(np.float32, copy=False)
    raise ValueError(f"Unknown E2B representation site: {site}")


def tensor_to_numpy(value: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            tensor = value.detach()
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.float()
            return tensor.cpu().numpy()
    except Exception:
        pass
    return np.asarray(value)


def select_last_logits(outputs: Any) -> np.ndarray | None:
    logits = getattr(outputs, "logits", None)
    if logits is None and isinstance(outputs, (tuple, list)) and outputs:
        logits = outputs[0]
    if logits is None:
        return None
    array = tensor_to_numpy(logits)
    if array.ndim == 3:
        return np.asarray(array[0, -1, :], dtype=np.float32)
    if array.ndim == 2:
        return np.asarray(array[-1, :], dtype=np.float32)
    if array.ndim == 1:
        return np.asarray(array, dtype=np.float32)
    return None


def hidden_tuple_to_layerwise(hidden_states: Any, layer_indices: list[int] | None, model_name: str, metadata: dict[str, Any]) -> Any | None:
    if not hidden_states:
        return None
    from src.models.base import LayerwiseStates
    from src.utils.hidden_states import subsample_hidden_state_tokens

    if layer_indices is None:
        indices = list(range(len(hidden_states)))
    else:
        indices = [int(idx) for idx in layer_indices if 0 <= int(idx) < len(hidden_states)]
    states: dict[int, np.ndarray] = {}
    for idx in indices:
        tensor = subsample_hidden_state_tokens(hidden_states[idx])
        array = tensor_to_numpy(tensor)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        elif array.ndim == 3:
            array = array[0]
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim == 2:
            states[int(idx)] = np.asarray(array, dtype=np.float32)
    return LayerwiseStates(states=states, model_name=model_name, metadata=metadata) if states else None


def _get_attr_path(obj: Any, path: str) -> Any | None:
    current = obj
    for part in path.split("."):
        current = getattr(current, part, None)
        if current is None:
            return None
    return current


def find_transformer_layers(loaded_model: Any) -> Any | None:
    """Best-effort discovery of the language transformer block stack."""
    try:
        import torch.nn as nn
    except Exception:
        nn = None  # type: ignore[assignment]

    candidate_paths = (
        "language_model.model.layers",
        "language_model.layers",
        "model.language_model.layers",
        "model.language_model.model.layers",
        "model.model.layers",
        "model.layers",
        "text_model.encoder.layers",
        "text_model.layers",
        "decoder.layers",
        "transformer.h",
        "transformer.layers",
        "llm.model.layers",
    )
    for path in candidate_paths:
        layers = _get_attr_path(loaded_model, path)
        if layers is not None and hasattr(layers, "__len__") and hasattr(layers, "__getitem__") and len(layers) > 0:
            return layers

    if nn is None or not hasattr(loaded_model, "named_modules"):
        return None
    best = None
    for name, module in loaded_model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            lname = name.lower()
            if "layer" in lname or lname.endswith(".h") or "block" in lname:
                if best is None or len(module) > len(best):
                    best = module
    return best


def expand_requested_layers(layer_indices: list[int] | None, loaded_model: Any) -> list[int]:
    layers = find_transformer_layers(loaded_model)
    if layers is None:
        return [] if layer_indices is None else [int(layer) for layer in layer_indices]
    n_layers = len(layers)
    if layer_indices is None:
        return list(range(n_layers))
    return [int(layer) for layer in layer_indices if 0 <= int(layer) < n_layers]


def _layer_output_to_numpy(output: Any) -> np.ndarray | None:
    if isinstance(output, (tuple, list)):
        if not output:
            return None
        output = output[0]
    array = tensor_to_numpy(output)
    if array.ndim == 3:
        array = array[0]
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        return None
    return np.asarray(array, dtype=np.float32)


def forward_cache_kwargs(model: Any) -> dict[str, Any]:
    """Return model-family-specific kwargs for plain forward extraction."""
    if getattr(model, "family", "") == "phi3v":
        # Phi-3.5-Vision remote code can call removed DynamicCache compatibility
        # methods during normal forward as well as generation on newer HF stacks.
        return {"use_cache": False}
    return {}


def hooked_forward_logits(model: Any, image: Any, prompt_text: str, layer_indices: list[int] | None) -> tuple[np.ndarray | None, Any | None, str]:
    """Forward pass that captures selected layer outputs without output_hidden_states."""
    loaded = getattr(model, "_model", None)
    layers = find_transformer_layers(loaded)
    if loaded is None or layers is None:
        return None, None, "transformer layer stack not discoverable for hook extraction"
    requested = expand_requested_layers(layer_indices, loaded)
    if not requested:
        return None, None, "no requested layers available in discovered transformer stack"

    from src.models.base import LayerwiseStates

    captured: dict[int, np.ndarray] = {}
    handles = []

    def make_hook(layer_id: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            array = _layer_output_to_numpy(output)
            if array is not None:
                captured[layer_id] = array

        return hook

    try:
        for layer_id in requested:
            handles.append(layers[layer_id].register_forward_hook(make_hook(layer_id)))
        inputs = model._prepare_inputs(image=image, text=prompt_text, add_generation_prompt=True)
        try:
            import torch

            with torch.no_grad():
                outputs = loaded(**inputs, output_hidden_states=False, **forward_cache_kwargs(model))
        except TypeError:
            import torch

            with torch.no_grad():
                outputs = loaded(**inputs, **forward_cache_kwargs(model))
        logits = select_last_logits(outputs)
    except Exception as exc:
        return None, None, f"hooked forward failed: {exc}"
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass

    states = LayerwiseStates(
        states={layer_id: captured[layer_id] for layer_id in requested if layer_id in captured},
        model_name=getattr(model, "name", "unknown"),
        metadata={"text": prompt_text, "add_generation_prompt": True, "capture": "forward_hooks"},
    )
    warning = "" if states.states else "hooked forward captured no requested layers"
    return logits, states if states.states else None, warning


def hooked_hidden_states(model: Any, image: Any, prompt_text: str, layer_indices: list[int] | None, *, add_generation_prompt: bool) -> tuple[Any | None, str]:
    """Capture selected layer outputs for non-logit latent sites."""
    loaded = getattr(model, "_model", None)
    layers = find_transformer_layers(loaded)
    if loaded is None or layers is None:
        return None, "transformer layer stack not discoverable for hook extraction"
    requested = expand_requested_layers(layer_indices, loaded)
    if not requested:
        return None, "no requested layers available in discovered transformer stack"

    from src.models.base import LayerwiseStates

    captured: dict[int, np.ndarray] = {}
    handles = []

    def make_hook(layer_id: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            array = _layer_output_to_numpy(output)
            if array is not None:
                captured[layer_id] = array

        return hook

    try:
        for layer_id in requested:
            handles.append(layers[layer_id].register_forward_hook(make_hook(layer_id)))
        inputs = model._prepare_inputs(image=image, text=prompt_text, add_generation_prompt=add_generation_prompt)
        try:
            import torch

            with torch.no_grad():
                loaded(**inputs, output_hidden_states=False, **forward_cache_kwargs(model))
        except TypeError:
            import torch

            with torch.no_grad():
                loaded(**inputs, **forward_cache_kwargs(model))
    except Exception as exc:
        return None, f"hooked hidden-state extraction failed: {exc}"
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass

    states = LayerwiseStates(
        states={layer_id: captured[layer_id] for layer_id in requested if layer_id in captured},
        model_name=getattr(model, "name", "unknown"),
        metadata={"text": prompt_text, "add_generation_prompt": add_generation_prompt, "capture": "forward_hooks"},
    )
    return (states, "") if states.states else (None, "hooked hidden-state extraction captured no requested layers")


def states_to_site_vectors(states_by_site: dict[str, Any], prompt_row: dict[str, Any], sites: list[str], cfg_hash: str, model_cfg: dict[str, Any]) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    vectors: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    layer_ids = sorted({layer for states in states_by_site.values() for layer in getattr(states, "layer_indices", [])})
    for layer_id in layer_ids:
        for site in sites:
            states = states_by_site.get(site)
            if states is None:
                continue
            array = get_layer_array(states, layer_id)
            vector = pool_from_array(array, site)
            vectors.append(vector)
            metadata.append(
                {
                    "row_index": -1,
                    "subset_id": prompt_row["subset_id"],
                    "original_sample_id": prompt_row.get("original_sample_id"),
                    "source": prompt_row.get("source"),
                    "stress_type": prompt_row.get("stress_type"),
                    "behavior_group": prompt_row.get("behavior_group"),
                    "condition_name": prompt_row.get("condition_name"),
                    "representation_site": site,
                    "layer_id": int(layer_id),
                    "vector_dim": int(vector.shape[-1]),
                    "model_alias": model_cfg.get("model_alias"),
                    "adapter_type": model_cfg.get("adapter_type", "generative_mllm"),
                    "image_id": prompt_row.get("image_id"),
                    "image_path": prompt_row.get("image_path"),
                    "prompt_version": prompt_row.get("prompt_version"),
                    "prompt_hash": prompt_row.get("prompt_hash"),
                    "config_hash": cfg_hash,
                }
            )
    return vectors, metadata


def resolved_model_identity(model: Any, model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return model identity fields and guard against alias fallback contamination."""
    expected_id = str(model_cfg.get("model_name_or_path") or "")
    resolved_id = str(getattr(model, "hf_model_id", getattr(model, "model_id", "")) or "")
    if expected_id and resolved_id and expected_id != resolved_id:
        raise RuntimeError(
            "Resolved model id does not match config model_name_or_path: "
            f"expected={expected_id} resolved={resolved_id}. "
            "Refusing to run because this would contaminate cross-model outputs."
        )
    loaded = getattr(model, "_model", None)
    loaded_config = getattr(loaded, "config", None)
    text_config = getattr(loaded_config, "text_config", None)
    hidden_size = getattr(loaded_config, "hidden_size", None)
    text_hidden_size = getattr(text_config, "hidden_size", None) if text_config is not None else None
    return {
        "resolved_model_name": getattr(model, "name", ""),
        "resolved_model_family": getattr(model, "family", ""),
        "resolved_model_id": resolved_id,
        "loaded_model_class": type(loaded).__name__ if loaded is not None else "",
        "loaded_hidden_size": hidden_size,
        "loaded_text_hidden_size": text_hidden_size,
    }


def model_forward_logits(model: Any, image: Any, prompt_text: str, layer_indices: list[int] | None) -> tuple[np.ndarray | None, Any | None, str]:
    hooked_logits, hooked_states, hooked_warning = hooked_forward_logits(model, image, prompt_text, layer_indices)
    if hooked_states is not None:
        return hooked_logits, hooked_states, hooked_warning
    if layer_indices is None:
        return hooked_logits, None, hooked_warning

    try:
        import torch

        inputs = model._prepare_inputs(image=image, text=prompt_text, add_generation_prompt=True)
        with torch.no_grad():
            outputs = model._model(**inputs, output_hidden_states=True, **forward_cache_kwargs(model))
        logits = select_last_logits(outputs)
        warning = ""
        try:
            states = hidden_tuple_to_layerwise(
                getattr(outputs, "hidden_states", None),
                layer_indices,
                getattr(model, "name", "unknown"),
                {"text": prompt_text, "add_generation_prompt": True},
            )
            if states is None:
                warning = "forward hidden_states unavailable or requested layers absent"
        except Exception as exc:
            states = None
            warning = f"forward hidden-state extraction failed: {exc}"
        if logits is None:
            warning = "; ".join(part for part in (warning, "forward logits unavailable") if part)
        warning = "; ".join(part for part in (hooked_warning, warning) if part)
        return logits, states, warning
    except Exception as exc:
        return None, None, "; ".join(part for part in (hooked_warning, str(exc)) if part)


def decode_generated_text(model: Any, outputs: Any, inputs: dict[str, Any]) -> str:
    try:
        decoded = model._decode_generated_batch(outputs, inputs["input_ids"], inputs.get("attention_mask"))
        return str(decoded[0]).strip()
    except Exception:
        pass
    tokenizer = getattr(getattr(model, "_processor", None), "tokenizer", None) or getattr(model, "_tokenizer", None)
    sequences = getattr(outputs, "sequences", outputs)
    input_len = int(inputs["attention_mask"][0].sum().item()) if "attention_mask" in inputs else int(inputs["input_ids"].shape[1])
    generated = sequences[0][input_len:]
    if tokenizer is None:
        return str(generated.tolist())
    return str(tokenizer.decode(generated, skip_special_tokens=True)).strip()


def generate_output_and_states(model: Any, image: Any, prompt_text: str, max_new_tokens: int, layer_indices: list[int] | None) -> tuple[str, dict[str, Any], Any | None, str]:
    """Generate from the exact E2B prompt and best-effort first-answer-token state.

    Hugging Face generation returns hidden states per decoding step. The first
    step is often the prompt/pre-answer state used to choose token 1; the second
    step, when present, contains the first generated token after it is fed back
    into the model. If a backend does not expose that structure, E2B falls back
    to `pre_answer_token` and records the warning in logit rows.
    """
    try:
        import torch
        from src.models.base import LayerwiseStates

        inputs = model._prepare_inputs(image=image, text=prompt_text, add_generation_prompt=True)
        if hasattr(model, "_generation_kwargs"):
            generation_kwargs = model._generation_kwargs(max_new_tokens=max(2, int(max_new_tokens)))
        else:
            generation_kwargs = {
                "max_new_tokens": max(2, int(max_new_tokens)),
                "do_sample": False,
            }
        with torch.no_grad():
            outputs = model._model.generate(
                **inputs,
                **generation_kwargs,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )
        raw_output = decode_generated_text(model, outputs, inputs)
        parsed = parse_ab_choice(raw_output)
        hidden_steps = getattr(outputs, "hidden_states", None)
        if not hidden_steps:
            return raw_output, parsed, None, "generation hidden_states unavailable"
        step = hidden_steps[1] if len(hidden_steps) > 1 else hidden_steps[0]
        wanted = set(layer_indices) if layer_indices is not None else None
        states: dict[int, np.ndarray] = {}
        for layer_id, tensor in enumerate(step):
            if wanted is not None and layer_id not in wanted:
                continue
            array = tensor_to_numpy(tensor)
            if array.ndim == 3:
                token = array[0, -1, :]
            elif array.ndim == 2:
                token = array[-1, :]
            elif array.ndim == 1:
                token = array
            else:
                continue
            states[layer_id] = np.asarray(token, dtype=np.float32)[None, :]
        if not states:
            return raw_output, parsed, None, "generation hidden_states did not contain requested layers"
        generated_states = LayerwiseStates(states=states, model_name=getattr(model, "name", "unknown"), metadata={"text": prompt_text, "site": "generated_answer_token"})
        return raw_output, parsed, generated_states, ""
    except Exception as exc:
        return f"ERROR: {exc}", {"parsed_choice": None, "parse_status": "invalid", "parse_reason": "model_error"}, None, f"generated_answer_token unavailable: {exc}"


def ab_token_ids(model: Any) -> tuple[int | None, int | None, str]:
    a_ids = tokenize_text(model, " A") or tokenize_text(model, "A")
    b_ids = tokenize_text(model, " B") or tokenize_text(model, "B")
    warning = ""
    if len(a_ids) != 1 or len(b_ids) != 1:
        warning = f"A/B tokenization is not single-token: A={a_ids} B={b_ids}"
    return (a_ids[0] if a_ids else None, b_ids[0] if b_ids else None, warning)


def ab_logit_row(prompt_row: dict[str, Any], logits: np.ndarray | None, a_id: int | None, b_id: int | None, raw_output: str, parsed: dict[str, Any], warning: str, cfg_hash: str) -> dict[str, Any]:
    logit_a = float(logits[a_id]) if logits is not None and a_id is not None and a_id < len(logits) else None
    logit_b = float(logits[b_id]) if logits is not None and b_id is not None and b_id < len(logits) else None
    margin = None if logit_a is None or logit_b is None else logit_a - logit_b
    expected = prompt_row.get("expected_choice")
    expected_margin = None
    if margin is not None and expected in {"A", "B"}:
        expected_margin = margin if expected == "A" else -margin
    return {
        "subset_id": prompt_row["subset_id"],
        "source": prompt_row.get("source"),
        "stress_type": prompt_row.get("stress_type"),
        "behavior_group": prompt_row.get("behavior_group"),
        "condition_name": prompt_row.get("condition_name"),
        "expected_choice": expected,
        "logit_A": logit_a,
        "logit_B": logit_b,
        "A_minus_B_margin": margin,
        "expected_logit_margin": expected_margin,
        "A_token_id": a_id,
        "B_token_id": b_id,
        "token_warning": warning,
        "raw_output": raw_output,
        "parsed_choice": parsed.get("parsed_choice"),
        "parse_status": parsed.get("parse_status"),
        "parse_reason": parsed.get("parse_reason"),
        "config_hash": cfg_hash,
    }


def extract_decision_vectors(prompt_rows: list[dict[str, Any]], config: dict[str, Any], args: argparse.Namespace, cfg_hash: str) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    model_cfg = dict(config.get("model", {}) or {})
    if args.model_alias:
        model_cfg["model_alias"] = args.model_alias
    model = resolve_generative_model(model_cfg)
    resolved_identity = resolved_model_identity(model, model_cfg)
    model.load()
    resolved_identity.update(resolved_model_identity(model, model_cfg))
    sites = resolve_representation_sites(config, args)
    layer_indices = resolve_layer_indices(config, args)
    expanded_layers = expand_requested_layers(layer_indices, getattr(model, "_model", None))
    if layer_indices is None and not expanded_layers:
        raise RuntimeError("Cannot run all-layer E2B because the model's transformer layers could not be discovered.")
    skip_generation_for_memory = layer_indices is None
    if skip_generation_for_memory and "generated_answer_token" in sites:
        sites = [site for site in sites if site != "generated_answer_token"]
    vectors: np.memmap | None = None
    vector_index = 0
    metadata: list[dict[str, Any]] = []
    logit_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    a_id, b_id, token_warning = ab_token_ids(model)
    progress_path = Path(config["output_dir"]) / "e2b_progress.log"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text("", encoding="utf-8")
    start_time = time.time()
    append_progress(
        progress_path,
        "started",
        prompts_total=len(prompt_rows),
        sites=",".join(sites),
        layers=",".join(str(layer) for layer in expanded_layers or layer_indices or []),
        generated_answer_token="skipped_for_all_layer_memory_safety" if skip_generation_for_memory else "enabled",
    )

    iterator = tqdm(prompt_rows, desc="E2B decision-state extraction", unit="prompt", disable=not progress_enabled(args))
    for prompt_index, prompt_row in enumerate(iterator, start=1):
        try:
            image = load_image(prompt_row["image_path"])
            final_states = None
            pre_states = None
            logits = None
            logit_error = ""
            if any(site in sites for site in ("final_prompt_token", "mean_all_tokens", "mean_text_tokens")):
                final_states, final_warning = hooked_hidden_states(model, image, str(prompt_row["prompt_text"]), layer_indices, add_generation_prompt=False)
                if final_states is None:
                    if layer_indices is None:
                        raise RuntimeError(final_warning)
                    final_states = model.extract_hidden_states(image, str(prompt_row["prompt_text"]), layer_indices=layer_indices)
                logit_error = "; ".join(part for part in (logit_error, final_warning) if part)
            if any(site in sites for site in ("pre_answer_token", "generated_answer_token")) or as_bool(config.get("metrics", {}).get("compute_ab_logit_margin", True)):
                logits, pre_states, logit_error = model_forward_logits(model, image, str(prompt_row["prompt_text"]), layer_indices)
            raw_output = ""
            parsed = {"parsed_choice": None, "parse_status": "not_run", "parse_reason": "disabled"}
            generated_states = None
            generated_warning = ""
            if skip_generation_for_memory:
                generated_warning = "generation skipped for all-layer memory safety"
            elif "generated_answer_token" in sites or as_bool(config.get("run", {}).get("save_raw_outputs", True)):
                raw_output, parsed, generated_states, generated_warning = generate_output_and_states(model, image, str(prompt_row["prompt_text"]), int(config.get("model", {}).get("max_new_tokens", 4)), layer_indices)
            states_by_site = {
                "final_prompt_token": final_states,
                "mean_all_tokens": final_states,
                "mean_text_tokens": final_states,
                "pre_answer_token": pre_states,
                "generated_answer_token": generated_states or pre_states,
            }
            row_vectors, row_meta = states_to_site_vectors(states_by_site, prompt_row, sites, cfg_hash, model_cfg)
            for meta_row in row_meta:
                meta_row.update(resolved_identity)
            if row_vectors and vectors is None:
                max_layers = len(expanded_layers or sorted({int(meta["layer_id"]) for meta in row_meta}))
                max_rows = len(prompt_rows) * len(sites) * max_layers
                vector_path = output_paths(Path(config["output_dir"]))["decision_vectors"]
                vector_path.parent.mkdir(parents=True, exist_ok=True)
                vectors = np.lib.format.open_memmap(
                    vector_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(max_rows, int(row_vectors[0].shape[-1])),
                )
            for vector, meta_row in zip(row_vectors, row_meta, strict=True):
                if vectors is None:
                    continue
                vectors[vector_index] = vector
                meta_row["row_index"] = vector_index
                meta_row["vector_index"] = vector_index
                metadata.append(meta_row)
                vector_index += 1
            logit_row = ab_logit_row(prompt_row, logits, a_id, b_id, raw_output, parsed, "; ".join(part for part in (token_warning, logit_error, generated_warning) if part), cfg_hash)
            logit_rows.append(logit_row)
            if not row_vectors:
                failures.append(
                    {
                        "subset_id": prompt_row.get("subset_id"),
                        "condition_name": prompt_row.get("condition_name"),
                        "error": "no decision vectors extracted",
                        "warning": logit_row.get("token_warning"),
                    }
                )
            if prompt_index % 10 == 0 or prompt_index == len(prompt_rows):
                elapsed = time.time() - start_time
                rate = prompt_index / elapsed if elapsed > 0 else 0.0
                remaining = len(prompt_rows) - prompt_index
                eta = remaining / rate if rate > 0 else None
                append_progress(
                    progress_path,
                    "running" if prompt_index < len(prompt_rows) else "extraction_complete",
                    prompts=f"{prompt_index}/{len(prompt_rows)}",
                    pct=round(100.0 * prompt_index / max(1, len(prompt_rows)), 2),
                    subset_id=prompt_row.get("subset_id"),
                    condition=prompt_row.get("condition_name"),
                    vectors=vector_index,
                    failures=len(failures),
                    elapsed=f"{elapsed:.1f}s",
                    eta="" if eta is None else f"{eta:.1f}s",
                )
            if prompt_index % 25 == 0:
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        except Exception as exc:
            failures.append({"subset_id": prompt_row.get("subset_id"), "condition_name": prompt_row.get("condition_name"), "error": str(exc)})

    if vectors is not None:
        vectors.flush()
    matrix = vectors[:vector_index] if vectors is not None else np.zeros((0, 0), dtype=np.float32)
    append_progress(progress_path, "closed", prompts=len(prompt_rows), vectors=vector_index, metadata_rows=len(metadata), failures=len(failures))
    return matrix, metadata, logit_rows, failures, resolved_identity


def vector_lookup(vectors: np.ndarray, metadata: list[dict[str, Any]]) -> dict[tuple[str, str, str, int], np.ndarray]:
    lookup: dict[tuple[str, str, str, int], np.ndarray] = {}
    for row in metadata:
        lookup[(str(row["subset_id"]), str(row["condition_name"]), str(row["representation_site"]), int(row["layer_id"]))] = np.asarray(vectors[int(row["row_index"])], dtype=np.float32)
    return lookup


def mean(values: Iterable[Any]) -> float | None:
    clean = []
    for value in values:
        if value in (None, ""):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            clean.append(numeric)
    return float(np.mean(clean)) if clean else None


def metric_rows_by_condition(vectors: np.ndarray, metadata: list[dict[str, Any]], *, show_progress: bool = False) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    meta: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in metadata:
        condition = str(row["condition_name"])
        stress_group = "stress_pair" if condition in STRESS_CONDITIONS else condition
        keys = [(str(row["representation_site"]), int(row["layer_id"]), condition)]
        if condition in STRESS_CONDITIONS:
            keys.append((str(row["representation_site"]), int(row["layer_id"]), stress_group))
        for key in keys:
            groups[key].append(int(row["row_index"]))
            meta[key] = row
    rows = []
    items = sorted(groups.items())
    iterator = tqdm(
        items,
        desc="E2B postprocess: condition metrics",
        unit="group",
        disable=not show_progress,
    )
    for (site, layer_id, condition), indices in iterator:
        matrix = np.asarray(vectors[indices], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        row = {
            "representation_site": site,
            "layer_id": layer_id,
            "condition_name": condition,
            "n_vectors": len(indices),
            "mean_activation_norm": float(np.mean(norms)) if len(norms) else None,
            "std_activation_norm": float(np.std(norms)) if len(norms) else None,
        }
        row.update(compression_row(matrix))
        rows.append(row)
    return rows


def distance_gap_rows(vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], *, show_progress: bool = False) -> list[dict[str, Any]]:
    lookup = vector_lookup(vectors, metadata)
    sites = sorted({str(row["representation_site"]) for row in metadata})
    layers = sorted({int(row["layer_id"]) for row in metadata})
    rows: list[dict[str, Any]] = []
    iterator = tqdm(
        records,
        desc="E2B postprocess: stress/preserve distances",
        unit="sample",
        disable=not show_progress,
    )
    for record in iterator:
        sid = str(record["subset_id"])
        for site in sites:
            for layer_id in layers:
                preserve = lookup.get((sid, "preserve_pair", site, layer_id))
                original = lookup.get((sid, "stress_original", site, layer_id))
                swapped = lookup.get((sid, "stress_swapped", site, layer_id))
                if preserve is None or (original is None and swapped is None):
                    continue
                stress_vectors = [vec for vec in (original, swapped) if vec is not None]
                stress = np.mean(np.vstack(stress_vectors), axis=0).astype(np.float32)
                rows.append(
                    {
                        "subset_id": sid,
                        "source": record.get("source"),
                        "stress_type": record.get("stress_type"),
                        "behavior_group": record.get("behavior_group"),
                        "representation_site": site,
                        "layer_id": layer_id,
                        "centered_cosine_gap": centered_cosine_distance(stress, preserve),
                        "l2_gap": l2_distance(stress, preserve),
                        "delta_norm_gap": float(np.linalg.norm(stress) - np.linalg.norm(preserve)),
                        "cosine_distance_stress_preserve": cosine_distance(stress, preserve),
                    }
                )
    return rows


def compression_gap_for_group(vectors: np.ndarray, metadata: list[dict[str, Any]], subset_ids: set[str], site: str, layer_id: int) -> dict[str, Any]:
    stress_indices = [
        int(row["row_index"])
        for row in metadata
        if row.get("subset_id") in subset_ids and row.get("condition_name") in STRESS_CONDITIONS and row.get("representation_site") == site and int(row["layer_id"]) == layer_id
    ]
    preserve_indices = [
        int(row["row_index"])
        for row in metadata
        if row.get("subset_id") in subset_ids and row.get("condition_name") == "preserve_pair" and row.get("representation_site") == site and int(row["layer_id"]) == layer_id
    ]
    if len(stress_indices) < 2 or len(preserve_indices) < 2:
        return {"pc1_gap": None, "participation_ratio_drop": None, "effective_rank_drop": None, "k90_drop": None}
    stress = compression_row(np.asarray(vectors[stress_indices], dtype=np.float32))
    preserve = compression_row(np.asarray(vectors[preserve_indices], dtype=np.float32))
    return {
        "pc1_stress_pair": stress["pc1_variance_ratio"],
        "pc1_preserve_pair": preserve["pc1_variance_ratio"],
        "pc1_gap": stress["pc1_variance_ratio"] - preserve["pc1_variance_ratio"],
        "pr_stress_pair": stress["participation_ratio"],
        "pr_preserve_pair": preserve["participation_ratio"],
        "participation_ratio_drop": preserve["participation_ratio"] - stress["participation_ratio"],
        "effective_rank_stress_pair": stress["effective_rank"],
        "effective_rank_preserve_pair": preserve["effective_rank"],
        "effective_rank_drop": preserve["effective_rank"] - stress["effective_rank"],
        "k90_drop": preserve["k90"] - stress["k90"],
    }


def aggregate_gap_rows(distance_rows: list[dict[str, Any]], vectors: np.ndarray, metadata: list[dict[str, Any]], records: list[dict[str, Any]], *, scope: str, group_field: str | None = None, show_progress: bool = False) -> list[dict[str, Any]]:
    sites = sorted({str(row["representation_site"]) for row in metadata})
    layers = sorted({int(row["layer_id"]) for row in metadata})
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    record_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = str(row.get(group_field) or "") if group_field else "overall"
        record_groups[key].append(row)
    for row in distance_rows:
        key = str(row.get(group_field) or "") if group_field else "overall"
        groups[key].append(row)
    output = []
    tasks: list[tuple[str, list[dict[str, Any]], str, int]] = []
    for key, group_records in record_groups.items():
        for site in sites:
            for layer_id in layers:
                tasks.append((key, group_records, site, layer_id))
    iterator = tqdm(
        tasks,
        desc=f"E2B postprocess: aggregate {scope}",
        unit="cell",
        disable=not show_progress,
    )
    for key, group_records, site, layer_id in iterator:
        subset_ids = {str(row["subset_id"]) for row in group_records}
        subset = [row for row in groups.get(key, []) if row.get("representation_site") == site and int(row.get("layer_id")) == layer_id]
        if not subset:
            continue
        compression = compression_gap_for_group(vectors, metadata, subset_ids, site, layer_id)
        output.append(
            {
                "scope": scope,
                "group": key,
                "source": key if group_field == "source" else "",
                "stress_type": key if group_field == "stress_type" else "",
                "behavior_group": key if group_field == "behavior_group" else "",
                "representation_site": site,
                "layer_id": layer_id,
                "n_samples": len(subset),
                "mean_centered_cosine_gap": mean(row.get("centered_cosine_gap") for row in subset),
                "mean_l2_gap": mean(row.get("l2_gap") for row in subset),
                "mean_delta_norm_gap": mean(row.get("delta_norm_gap") for row in subset),
                "mean_cosine_distance_stress_preserve": mean(row.get("cosine_distance_stress_preserve") for row in subset),
                **compression,
            }
        )
    return output


def correct_only_rows(gap_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in gap_rows if row.get("scope") == "behavior_group" and row.get("behavior_group") == "strict_correct"]


def best_row(rows: list[dict[str, Any]], preferred_sites: list[str]) -> dict[str, Any]:
    preferred_rank = {site: idx for idx, site in enumerate(preferred_sites)}

    def score(row: dict[str, Any]) -> tuple[float, float, float, int]:
        distance = float(row.get("mean_cosine_distance_stress_preserve") or 0.0)
        pc1 = float(row.get("pc1_gap") or 0.0)
        rank = float(row.get("effective_rank_drop") or 0.0)
        site_rank = -preferred_rank.get(str(row.get("representation_site")), 999)
        return (distance + max(pc1, 0.0) + max(rank, 0.0) * 0.01, distance, pc1, site_rank)

    return max(rows, key=score, default={})


def margin_summary(logit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    stress = [row for row in logit_rows if row.get("condition_name") in STRESS_CONDITIONS]
    preserve = [row for row in logit_rows if row.get("condition_name") == "preserve_pair"]
    valid = [row for row in logit_rows if row.get("parse_status") == "valid"]
    return {
        "parse_rate": len(valid) / len(logit_rows) if logit_rows else None,
        "mean_stress_expected_logit_margin": mean(row.get("expected_logit_margin") for row in stress),
        "mean_preserve_A_minus_B_margin": mean(row.get("A_minus_B_margin") for row in preserve),
        "logit_available_rate": sum(row.get("A_minus_B_margin") is not None for row in logit_rows) / len(logit_rows) if logit_rows else None,
    }


def determine_status(best: dict[str, Any]) -> str:
    if not best:
        return "FAIL"
    distance = float(best.get("mean_cosine_distance_stress_preserve") or 0.0)
    pc1 = float(best.get("pc1_gap") or 0.0)
    rank = float(best.get("effective_rank_drop") or 0.0)
    if distance > 1e-4 and (pc1 > 0 or rank > 0):
        return "PASS"
    if distance > 1e-4 or pc1 > 0 or rank > 0:
        return "PASS_WITH_WARNINGS"
    return "FAIL"


def write_report(path: Path, config: dict[str, Any], cfg_hash: str, records: list[dict[str, Any]], best: dict[str, Any], margins: dict[str, Any], status: str) -> None:
    counts = Counter(row.get("behavior_group") for row in records)
    lines = [
        "# E2B Pairwise Decision-State Probe Report",
        "",
        "## Overview",
        "",
        "E2B was run after E2R invalidated the E2.5 single-caption signal. It probes the same A/B forced-choice decision setup used by E1.",
        "",
        f"- model: `{config.get('model', {}).get('model_alias')}`",
        f"- subset path: `{config.get('subset_path')}`",
        f"- E1 behavior path: `{config.get('e1_behavior_path')}`",
        f"- output directory: `{config.get('output_dir')}`",
        "",
        "## Cache/Config Integrity",
        "",
        f"- config_hash: `{cfg_hash}`",
        f"- prompt_hash: `{prompt_hash(str(config.get('prompt', {}).get('template') or ''))}`",
        "",
        "## Behavior Group Recap",
        "",
        f"- strict_correct: `{counts.get('strict_correct', 0)}`",
        f"- one_side_correct: `{counts.get('one_side_correct', 0)}`",
        f"- both_wrong: `{counts.get('both_wrong', 0)}`",
        "",
        "## A/B Decision-State Diagnostics",
        "",
        f"- generated answer parse rate: `{margins.get('parse_rate')}`",
        f"- A/B logit availability: `{margins.get('logit_available_rate')}`",
        f"- mean stress expected logit margin: `{margins.get('mean_stress_expected_logit_margin')}`",
        f"- mean preserve A-minus-B margin: `{margins.get('mean_preserve_A_minus_B_margin')}`",
        "",
        "## Correct-Only Stress-vs-Preserve Analysis",
        "",
        f"- best representation site: `{best.get('representation_site')}`",
        f"- best layer: `{best.get('layer_id')}`",
        f"- decision-state distance gap: `{best.get('mean_cosine_distance_stress_preserve')}`",
        f"- PC1 gap: `{best.get('pc1_gap')}`",
        f"- rank drop: `{best.get('effective_rank_drop')}`",
        "",
        "## Decision",
        "",
        f"`{status}`",
        "",
        "## Recommended Next Step",
        "",
    ]
    if status == "PASS":
        lines.append("Rerun E2B on the full fixed subset if this was a debug run, then run E3 selectivity using the same decision-state configuration.")
    elif status == "PASS_WITH_WARNINGS":
        lines.append("Inspect source/stress-type specificity before using the signal; if stable, rerun E2B full subset.")
    else:
        lines.append("Run multi-model latent probe screening on qwen3vl_8b and Gemma before continuing.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-max-samples", type=int)
    parser.add_argument("--full-subset", action="store_true")
    parser.add_argument("--model-alias")
    parser.add_argument("--representation-sites", help="Comma-separated site override, e.g. pre_answer_token,final_prompt_token")
    parser.add_argument("--layers", help="Comma-separated layer override, e.g. 35 or 31,35")
    parser.add_argument(
        "--resume-from-vectors",
        action="store_true",
        help="Skip model forward passes and recompute postprocess outputs from decision_vectors.npy plus sidecar files.",
    )
    parser.add_argument(
        "--resume-postprocess",
        dest="resume_from_vectors",
        action="store_true",
        help="Alias for --resume-from-vectors.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = read_config(config_path)
    if args.model_alias:
        config.setdefault("model", {})["model_alias"] = args.model_alias
    if args.full_subset:
        config.setdefault("run", {})["full_subset"] = True
    if args.debug_max_samples is not None:
        config.setdefault("run", {})["debug_max_samples"] = args.debug_max_samples
        config.setdefault("run", {})["full_subset"] = False

    output_dir = Path(config["output_dir"])
    paths = output_paths(output_dir)
    cfg_hash = config_hash(config)
    overwrite = args.overwrite or as_bool(config.get("overwrite", False))
    ensure_writable(paths, overwrite or args.resume_from_vectors, args.dry_run)
    validate_cache_config(paths["decision_vectors_metadata"], cfg_hash, config, overwrite=overwrite)

    subset = attach_resolved_image_paths(load_jsonl(Path(config["subset_path"])), config)
    behavior = load_jsonl(Path(config["e1_behavior_path"]))
    debug_limit = args.debug_max_samples
    if debug_limit is None:
        debug_limit = config.get("run", {}).get("debug_max_samples")
    require_full_behavior = as_bool(config.get("run", {}).get("full_subset", False)) and debug_limit in (None, "", 0)
    validate_subset_behavior_alignment(subset, behavior, require_full_behavior)
    labels = create_behavior_pair_labels(behavior)
    records = choose_records(subset, labels, config, args)
    prompt_rows = build_pairwise_prompts(records, config)
    audit_rows = prompt_audit_rows(prompt_rows, cfg_hash)

    if args.dry_run:
        vectors = np.zeros((0, 0), dtype=np.float32)
        metadata: list[dict[str, Any]] = []
        logit_rows: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        resolved_identity: dict[str, Any] = {}
    elif args.resume_from_vectors:
        append_progress(paths["progress_log"], "resume_from_vectors_started")
        vectors, metadata, logit_rows, failures = load_cached_extraction(paths)
        resolved_identity = {"resume_from_vectors": True}
        append_progress(
            paths["progress_log"],
            "resume_from_vectors_loaded",
            vectors=int(vectors.shape[0]),
            metadata_rows=len(metadata),
            failures=len(failures),
            logit_rows=len(logit_rows),
        )
    else:
        vectors, metadata, logit_rows, failures, resolved_identity = extract_decision_vectors(prompt_rows, config, args, cfg_hash)
        write_extraction_sidecars(paths, audit_rows, metadata, failures, logit_rows)

    show_postprocess_progress = progress_enabled(args)
    if not args.dry_run:
        append_progress(paths["progress_log"], "postprocess_started", metadata_rows=len(metadata), samples=len(records))
    metric_rows = metric_rows_by_condition(vectors, metadata, show_progress=show_postprocess_progress) if len(metadata) else []
    if not args.dry_run:
        append_progress(paths["progress_log"], "postprocess_condition_metrics_done", rows=len(metric_rows))
    distance_rows = distance_gap_rows(vectors, metadata, records, show_progress=show_postprocess_progress) if len(metadata) else []
    if not args.dry_run:
        append_progress(paths["progress_log"], "postprocess_distance_gaps_done", rows=len(distance_rows))
    gap_rows = aggregate_gap_rows(distance_rows, vectors, metadata, records, scope="overall", show_progress=show_postprocess_progress)
    if not args.dry_run:
        append_progress(paths["progress_log"], "postprocess_aggregate_overall_done", rows=len(gap_rows))
    behavior_rows = aggregate_gap_rows(distance_rows, vectors, metadata, records, scope="behavior_group", group_field="behavior_group", show_progress=show_postprocess_progress)
    if not args.dry_run:
        append_progress(paths["progress_log"], "postprocess_aggregate_behavior_group_done", rows=len(behavior_rows))
    source_rows = aggregate_gap_rows(distance_rows, vectors, metadata, records, scope="source", group_field="source", show_progress=show_postprocess_progress)
    if not args.dry_run:
        append_progress(paths["progress_log"], "postprocess_aggregate_source_done", rows=len(source_rows))
    stress_rows = aggregate_gap_rows(distance_rows, vectors, metadata, records, scope="stress_type", group_field="stress_type", show_progress=show_postprocess_progress)
    if not args.dry_run:
        append_progress(paths["progress_log"], "postprocess_aggregate_stress_type_done", rows=len(stress_rows))
    correct_rows = correct_only_rows(behavior_rows)
    best = best_row(correct_rows, list(config.get("preferred_sites", [])))
    margins = margin_summary(logit_rows)
    status = determine_status(best)

    if not args.dry_run:
        paths["decision_vectors"].parent.mkdir(parents=True, exist_ok=True)
        if hasattr(vectors, "flush"):
            vectors.flush()
        elif not paths["decision_vectors"].exists():
            np.save(paths["decision_vectors"], vectors)
        if args.resume_from_vectors:
            write_csv(paths["prompt_audit"], audit_rows)
        write_csv(paths["latent_metric_by_site_layer_condition"], metric_rows)
        write_csv(paths["stress_preserve_decision_gaps"], gap_rows)
        write_csv(paths["correct_only_decision_instability"], correct_rows)
        write_csv(paths["behavior_group_comparison"], behavior_rows)
        write_csv(paths["source_breakdown"], source_rows)
        write_csv(paths["stress_type_breakdown"], stress_rows)
        write_report(paths["report"], config, cfg_hash, records, best, margins, status)
        write_json(
            paths["metadata"],
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "git_commit": git_commit_hash(),
                "config_path": str(config_path),
                "config_hash": cfg_hash,
                "config": config,
                "n_records": len(records),
                "n_prompts": len(prompt_rows),
                "n_vectors": len(metadata),
                "representation_sites": resolve_representation_sites(config, args),
                "layer_indices": resolve_layer_indices(config, args),
                "resolved_model": resolved_identity,
                "failures": failures,
                "status": status,
            },
        )
        append_progress(paths["progress_log"], "postprocess_outputs_written", status=status)

    counts = Counter(row.get("behavior_group") for row in records)
    print("E2B Pairwise Decision-State Probe completed.")
    print(f"- model: {config.get('model', {}).get('model_alias')}")
    print(f"- total samples: {len(records)}")
    print(f"- behavior group counts: strict_correct={counts.get('strict_correct', 0)}, one_side_correct={counts.get('one_side_correct', 0)}, both_wrong={counts.get('both_wrong', 0)}")
    print(f"- parse rate: {margins.get('parse_rate')}")
    print(f"- best representation site: {best.get('representation_site')}")
    print(f"- best layer: {best.get('layer_id')}")
    print(f"- correct-only stress-vs-preserve distance gap: {best.get('mean_cosine_distance_stress_preserve')}")
    print(f"- correct-only PC1 gap: {best.get('pc1_gap')}")
    print(f"- correct-only rank drop: {best.get('effective_rank_drop')}")
    print(f"- A/B logit margin summary: stress_expected={margins.get('mean_stress_expected_logit_margin')}, preserve_A_minus_B={margins.get('mean_preserve_A_minus_B_margin')}")
    print(f"- status: {status}")
    if status == "PASS":
        print("- recommended next step: rerun E2B full subset if this was debug, then run E3 selectivity using the same decision-state config.")
    elif status == "PASS_WITH_WARNINGS":
        print("- recommended next step: inspect source/stress-type specificity, then rerun E2B full subset if stable.")
    else:
        print("- recommended next step: run multi-model latent probe screening on qwen3vl_8b and Gemma before continuing.")


if __name__ == "__main__":
    main()
