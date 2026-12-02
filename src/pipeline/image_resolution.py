"""Source-aware local image resolution for build-time substrate exports."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass
class ImageResolutionConfig:
    coco_roots: tuple[Path, ...] = ()
    winoground_roots: tuple[Path, ...] = ()
    extra_roots: tuple[Path, ...] = ()
    sugarcrepe_replace_att_cache_dirs: tuple[Path, ...] = ()
    sugarcrepe_swap_obj_cache_dirs: tuple[Path, ...] = ()
    winoground_cache_dirs: tuple[Path, ...] = ()
    aro_relation_cache_dirs: tuple[Path, ...] = ()
    aro_attribution_cache_dirs: tuple[Path, ...] = ()
    aro_order_cache_dirs: tuple[Path, ...] = ()
    sugarcrepe_extracted_root: Path | None = None
    winoground_extracted_root: Path | None = None
    aro_extracted_root: Path | None = None


@dataclass
class ImageResolutionResult:
    image_path: str | None
    image_available: bool
    image_resolution_source: str | None
    image_resolution_status: str
    attempted_roots: list[str] = field(default_factory=list)


def _existing_roots(roots: tuple[Path, ...]) -> list[Path]:
    return [root for root in roots if root.exists() and root.is_dir()]


def _coerce_metadata(record: dict[str, Any]) -> dict[str, Any]:
    return dict((record.get("metadata") or {}).get("source_metadata") or {})


def _record_metadata(record: dict[str, Any]) -> dict[str, Any]:
    return dict(record.get("metadata") or {})


def _explicit_path_candidates(record: dict[str, Any]) -> list[Path]:
    metadata = _coerce_metadata(record)
    candidates: list[Path] = []
    for value in [
        record.get("image_path"),
        record.get("image_path_hint"),
        record.get("image_filename"),
        record.get("image_reference"),
        metadata.get("image_path"),
        metadata.get("image_path_hint"),
        metadata.get("image_filename"),
        metadata.get("image_reference"),
        metadata.get("filename"),
        metadata.get("file_name"),
        metadata.get("filepath"),
        metadata.get("path"),
    ]:
        if not value:
            continue
        path = Path(str(value))
        candidates.append(path)
    return candidates


def _resolve_explicit_path(
    record: dict[str, Any],
    config: ImageResolutionConfig,
) -> ImageResolutionResult | None:
    for path in _explicit_path_candidates(record):
        candidates = [path]
        if not path.is_absolute():
            candidates.extend(root / path for root in _existing_roots(config.extra_roots))
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return ImageResolutionResult(
                    image_path=str(candidate),
                    image_available=True,
                    image_resolution_source="explicit_metadata_path",
                    image_resolution_status="resolved",
                    attempted_roots=[str(candidate.parent)],
                )
    return None


def _is_coco_style_id(value: Any) -> bool:
    if isinstance(value, int):
        return value >= 1000
    if isinstance(value, str):
        stripped = value.strip()
        return bool(re.fullmatch(r"\d{6,12}", stripped))
    return False


def _coco_filename_candidates(record: dict[str, Any]) -> list[str]:
    metadata = _coerce_metadata(record)
    candidates: list[str] = []
    for value in [
        record.get("image_filename"),
        record.get("image_reference"),
        metadata.get("file_name"),
        metadata.get("filename"),
        metadata.get("coco_filename"),
        record.get("image_id"),
        metadata.get("image_id"),
    ]:
        if value in (None, ""):
            continue
        if isinstance(value, str) and value.lower().endswith((".jpg", ".jpeg", ".png")):
            candidates.append(value)
            continue
        if _is_coco_style_id(value):
            candidates.append(f"{int(str(value)):012d}.jpg")
    return list(dict.fromkeys(candidates))


def _resolve_coco_local(record: dict[str, Any], config: ImageResolutionConfig) -> ImageResolutionResult:
    roots = _existing_roots(config.coco_roots)
    attempted_roots = [str(root) for root in roots]
    for filename in _coco_filename_candidates(record):
        for root in roots:
            candidate = root / filename
            if candidate.exists() and candidate.is_file():
                return ImageResolutionResult(
                    image_path=str(candidate),
                    image_available=True,
                    image_resolution_source="coco_local",
                    image_resolution_status="resolved",
                    attempted_roots=attempted_roots,
                )
    status = "missing_local_asset" if roots else "missing_resolution_root"
    return ImageResolutionResult(
        image_path=None,
        image_available=False,
        image_resolution_source="coco_local",
        image_resolution_status=status,
        attempted_roots=attempted_roots,
    )


def _winoground_filename_candidates(record: dict[str, Any]) -> list[str]:
    metadata = _coerce_metadata(record)
    sample_id = str((record.get("metadata") or {}).get("sample_id") or record.get("pair_id") or "")
    pair_id = metadata.get("pair_id")
    variant = metadata.get("variant")
    candidates: list[str] = []
    if pair_id is not None and variant in {"img0", "img1"}:
        variant_idx = "0" if variant == "img0" else "1"
        candidates.extend([
            f"ex_{pair_id}_img_{variant_idx}.png",
            f"ex_{pair_id}_img_{variant_idx}.jpg",
            f"{pair_id}_{variant}.png",
            f"{pair_id}_{variant}.jpg",
        ])
    match = re.fullmatch(r"winoground_(\d+)_img([01])", sample_id)
    if match:
        pair_num, variant_num = match.groups()
        candidates.extend([
            f"ex_{pair_num}_img_{variant_num}.png",
            f"ex_{pair_num}_img_{variant_num}.jpg",
        ])
    return list(dict.fromkeys(candidates))


def _resolve_winoground_local(record: dict[str, Any], config: ImageResolutionConfig) -> ImageResolutionResult:
    cache_extract = _resolve_winoground_cache_extract(record, config)
    if cache_extract is not None and cache_extract.image_available:
        return cache_extract
    roots = _existing_roots(config.winoground_roots)
    attempted_roots = [str(root) for root in roots]
    for filename in _winoground_filename_candidates(record):
        for root in roots:
            candidate = root / filename
            if candidate.exists() and candidate.is_file():
                return ImageResolutionResult(
                    image_path=str(candidate),
                    image_available=True,
                    image_resolution_source="winoground_local",
                    image_resolution_status="resolved",
                    attempted_roots=attempted_roots,
                )
    if cache_extract is not None:
        return cache_extract
    status = "missing_local_asset" if roots else "missing_resolution_root"
    return ImageResolutionResult(
        image_path=None,
        image_available=False,
        image_resolution_source="winoground_local",
        image_resolution_status=status,
        attempted_roots=attempted_roots,
    )


def _aro_subset_key(subset: str | None) -> str | None:
    if subset in {"relation", "visual_relation"}:
        return "visual_relation"
    if subset in {"attribution", "visual_attribution"}:
        return "visual_attribution"
    if subset in {"order", "coco_order"}:
        return "coco_order"
    return None


def _sugarcrepe_subset_key(subset: str | None) -> str | None:
    if subset in {"replace_att", "swap_obj"}:
        return subset
    return None


def _aro_cache_dirs(subset_key: str | None, config: ImageResolutionConfig) -> tuple[Path, ...]:
    if subset_key == "visual_relation":
        return config.aro_relation_cache_dirs
    if subset_key == "visual_attribution":
        return config.aro_attribution_cache_dirs
    if subset_key == "coco_order":
        return config.aro_order_cache_dirs
    return ()


def _sugarcrepe_cache_dirs(subset_key: str | None, config: ImageResolutionConfig) -> tuple[Path, ...]:
    if subset_key == "replace_att":
        return config.sugarcrepe_replace_att_cache_dirs
    if subset_key == "swap_obj":
        return config.sugarcrepe_swap_obj_cache_dirs
    return ()


def _aro_raw_index(record: dict[str, Any]) -> int | None:
    source_metadata = _coerce_metadata(record)
    raw_index = source_metadata.get("raw_index")
    if isinstance(raw_index, int):
        return raw_index
    if isinstance(raw_index, str) and raw_index.isdigit():
        return int(raw_index)
    sample_id = str(_record_metadata(record).get("sample_id") or "")
    subset = str(record.get("subset") or "")
    match = re.fullmatch(rf"aro_{re.escape(subset)}_(\d+)", sample_id)
    if match:
        return int(match.group(1))
    return None


@lru_cache(maxsize=16)
def _hf_arrow_ranges(cache_dirs: tuple[str, ...]) -> list[tuple[int, int, str]]:
    import pyarrow.ipc as ipc

    ranges: list[tuple[int, int, str]] = []
    start = 0
    for raw_dir in cache_dirs:
        root = Path(raw_dir)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.arrow")):
            with path.open("rb") as handle:
                num_rows = ipc.open_stream(handle).read_all().num_rows
            ranges.append((start, start + num_rows, str(path)))
            start += num_rows
    return ranges


def _hf_cached_row(cache_dirs: tuple[str, ...], raw_index: int) -> dict[str, Any] | None:
    import pyarrow.ipc as ipc

    for start, end, raw_path in _hf_arrow_ranges(cache_dirs):
        if start <= raw_index < end:
            offset = raw_index - start
            path = Path(raw_path)
            with path.open("rb") as handle:
                table = ipc.open_stream(handle).read_all().slice(offset, 1)
            rows = table.to_pylist()
            return rows[0] if rows else None
    return None


def _winoground_pair_id(record: dict[str, Any]) -> int | None:
    source_metadata = _coerce_metadata(record)
    pair_id = source_metadata.get("pair_id")
    if isinstance(pair_id, int):
        return pair_id
    if isinstance(pair_id, str) and pair_id.isdigit():
        return int(pair_id)
    sample_id = str(_record_metadata(record).get("sample_id") or "")
    match = re.fullmatch(r"winoground_(\d+)_img[01]", sample_id)
    if match:
        return int(match.group(1))
    return None


def _winoground_variant(record: dict[str, Any]) -> str | None:
    source_metadata = _coerce_metadata(record)
    variant = source_metadata.get("variant")
    if isinstance(variant, str) and variant in {"img0", "img1"}:
        return variant
    sample_id = str(_record_metadata(record).get("sample_id") or "")
    match = re.fullmatch(r"winoground_(\d+)_img([01])", sample_id)
    if match:
        return f"img{match.group(2)}"
    return None


def _bytes_suffix(image_bytes: bytes | None, fallback_path: str | None) -> str:
    if fallback_path:
        suffix = Path(fallback_path).suffix
        if suffix:
            return suffix
    if image_bytes:
        if image_bytes.startswith(b"\xff\xd8\xff"):
            return ".jpg"
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return ".png"
        if image_bytes.startswith((b"GIF87a", b"GIF89a")):
            return ".gif"
        if image_bytes.startswith(b"BM"):
            return ".bmp"
    return ".img"


def _cache_extract_result(
    *,
    row: dict[str, Any] | None,
    image_field_name: str,
    output_path: Path,
    resolution_source: str,
    attempted_roots: list[str],
) -> ImageResolutionResult:
    if not row:
        return ImageResolutionResult(
            image_path=None,
            image_available=False,
            image_resolution_source=resolution_source,
            image_resolution_status="missing_cache_row",
            attempted_roots=attempted_roots,
        )

    image_field = row.get(image_field_name)
    if not isinstance(image_field, dict) or image_field.get("bytes") is None:
        return ImageResolutionResult(
            image_path=None,
            image_available=False,
            image_resolution_source=resolution_source,
            image_resolution_status="missing_cache_image_bytes",
            attempted_roots=attempted_roots,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        output_path.write_bytes(image_field["bytes"])
    return ImageResolutionResult(
        image_path=str(output_path),
        image_available=True,
        image_resolution_source=resolution_source,
        image_resolution_status="resolved",
        attempted_roots=attempted_roots,
    )


def _resolve_aro_cache_extract(record: dict[str, Any], config: ImageResolutionConfig) -> ImageResolutionResult | None:
    subset_key = _aro_subset_key(str(record.get("subset") or ""))
    cache_dirs = tuple(str(path) for path in _existing_roots(_aro_cache_dirs(subset_key, config)))
    raw_index = _aro_raw_index(record)
    extract_root = config.aro_extracted_root
    if not cache_dirs or raw_index is None or extract_root is None or subset_key not in {"visual_relation", "visual_attribution", "coco_order"}:
        return None

    row = _hf_cached_row(cache_dirs, raw_index)
    image_field_name = "image" if subset_key in {"visual_relation", "visual_attribution"} else "images"
    image_field = row.get(image_field_name) if row else None
    image_path = image_field.get("path") if isinstance(image_field, dict) else None
    filename = Path(str(image_path)).name if image_path else f"{subset_key}-{raw_index}{_bytes_suffix(image_field.get('bytes') if isinstance(image_field, dict) else None, image_path)}"
    output_path = extract_root / subset_key / filename
    return _cache_extract_result(
        row=row,
        image_field_name=image_field_name,
        output_path=output_path,
        resolution_source="aro_hf_cache_extract",
        attempted_roots=[*cache_dirs, str(extract_root)],
    )


def _resolve_winoground_cache_extract(
    record: dict[str, Any],
    config: ImageResolutionConfig,
) -> ImageResolutionResult | None:
    cache_dirs = tuple(str(path) for path in _existing_roots(config.winoground_cache_dirs))
    pair_id = _winoground_pair_id(record)
    variant = _winoground_variant(record)
    extract_root = config.winoground_extracted_root
    if not cache_dirs or pair_id is None or variant is None or extract_root is None:
        return None

    row = _hf_cached_row(cache_dirs, pair_id)
    image_field_name = "image_0" if variant == "img0" else "image_1"
    image_field = row.get(image_field_name) if row else None
    image_path = image_field.get("path") if isinstance(image_field, dict) else None
    filename = Path(str(image_path)).name if image_path else f"winoground-{pair_id}-{variant}{_bytes_suffix(image_field.get('bytes') if isinstance(image_field, dict) else None, image_path)}"
    output_path = extract_root / filename
    return _cache_extract_result(
        row=row,
        image_field_name=image_field_name,
        output_path=output_path,
        resolution_source="winoground_hf_cache_extract",
        attempted_roots=[*cache_dirs, str(extract_root)],
    )


def _resolve_sugarcrepe_cache_extract(
    record: dict[str, Any],
    config: ImageResolutionConfig,
) -> ImageResolutionResult | None:
    subset_key = _sugarcrepe_subset_key(str(record.get("subset") or ""))
    cache_dirs = tuple(str(path) for path in _existing_roots(_sugarcrepe_cache_dirs(subset_key, config)))
    raw_index = _aro_raw_index(record)
    extract_root = config.sugarcrepe_extracted_root
    if not cache_dirs or raw_index is None or extract_root is None or subset_key is None:
        return None

    row = _hf_cached_row(cache_dirs, raw_index)
    image_field = row.get("image") if row else None
    image_path = image_field.get("path") if isinstance(image_field, dict) else None
    filename = Path(str(image_path)).name if image_path else f"{subset_key}-{raw_index}{_bytes_suffix(image_field.get('bytes') if isinstance(image_field, dict) else None, image_path)}"
    output_path = extract_root / subset_key / filename
    return _cache_extract_result(
        row=row,
        image_field_name="image",
        output_path=output_path,
        resolution_source="sugarcrepe_hf_cache_extract",
        attempted_roots=[*cache_dirs, str(extract_root)],
    )


def _resolve_aro_local(record: dict[str, Any], config: ImageResolutionConfig) -> ImageResolutionResult:
    cache_extract = _resolve_aro_cache_extract(record, config)
    if cache_extract is not None and cache_extract.image_available:
        return cache_extract
    if _is_coco_style_id(record.get("image_id")):
        coco_result = _resolve_coco_local(record, config)
        if coco_result.image_available:
            return coco_result
    if cache_extract is not None:
        return cache_extract
    return ImageResolutionResult(
        image_path=None,
        image_available=False,
        image_resolution_source="aro_local",
        image_resolution_status="missing_local_asset",
        attempted_roots=[str(root) for root in _existing_roots(config.coco_roots)]
        + [str(root) for root in _existing_roots(config.extra_roots)],
    )


def resolve_image_path(record: dict[str, Any], config: ImageResolutionConfig) -> ImageResolutionResult:
    """Resolve a local image path for a substrate row when possible."""
    explicit = _resolve_explicit_path(record, config)
    if explicit is not None:
        return explicit

    source = str(record.get("source") or "").lower()
    metadata = _coerce_metadata(record)

    if source == "sugarcrepe":
        coco_result = _resolve_coco_local(record, config)
        if coco_result.image_available:
            return coco_result
        cache_extract = _resolve_sugarcrepe_cache_extract(record, config)
        if cache_extract is not None:
            return cache_extract
        return coco_result

    if source == "aro":
        return _resolve_aro_local(record, config)

    if source == "winoground":
        return _resolve_winoground_local(record, config)

    return ImageResolutionResult(
        image_path=None,
        image_available=False,
        image_resolution_source=None,
        image_resolution_status="unsupported_source",
        attempted_roots=[],
    )
