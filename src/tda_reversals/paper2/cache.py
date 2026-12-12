"""Portable, lossless caches for the Paper 2 micro versus static-PD contrast.

Schema 1 stores float64 features/labels, int64 UTC microseconds, and a UTF-8
JSON metadata byte array. No objects or pickle are accepted. Source hashes
normalize CRLF to LF. Embedded hashes check consistency, not authenticity:
provenance needs a trusted cache digest.
No zigzag or sequence-model arrays are present, and static-only row alignment
has not been established as identical to the historical three-arm run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.baselines import GBTBaseline
from tda_reversals.paper2.evaluation import evaluate_incremental
from tda_reversals.paper2.purged_cv import PurgedWalkForward
from tda_reversals.paper2.tail_label import TailLabelConfig, label_lookahead_us

SCHEMA_VERSION = 1
MAX_CACHE_BYTES = 256 * 1024**2
ARRAY_NAMES = {"micro", "static", "y", "decision_ts"}


def canonical_json(value: object) -> bytes:
    """Encode metadata deterministically, rejecting non-finite JSON numbers."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def json_sha256(value: object) -> str:
    """Hash the canonical UTF-8 JSON representation."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: Path) -> str:
    """Hash a file with bounded temporary memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_sha256(path: Path) -> str:
    """Hash source text with CRLF normalized to LF for checkout portability."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_calibration_boundary(
    grid_start_us: int,
    train_end_us: int,
    step_us: int,
    horizon_us: int,
    test_start_us: int,
) -> int:
    """Reject calibration that reads a held-out timestamp, including returns.

    The last selected grid point is strictly before ``train_end_us``. Its
    forward-return endpoint must also precede the first test timestamp.
    """
    last_grid = (
        grid_start_us + ((train_end_us - 1 - grid_start_us) // step_us) * step_us
    )
    dependency_end = last_grid + horizon_us
    if train_end_us > test_start_us or dependency_end >= test_start_us:
        raise ValueError("Calibration overlaps the first held-out fold")
    return dependency_end


def _array_sha256(array: np.ndarray) -> str:
    h = hashlib.sha256(canonical_json([array.dtype.str, list(array.shape)]))
    h.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return h.hexdigest()


@dataclass
class StaticCache:
    """Validated matrices and their generation/evaluation metadata."""

    arrays: dict[str, np.ndarray]
    metadata: dict


def model_config() -> dict:
    """Return the unfitted default GBT parameters recorded in cache metadata."""
    return {k: v for k, v in asdict(GBTBaseline()).items() if k != "_model"}


def validate_cache(cache: StaticCache) -> None:
    """Validate the schema and report malformed metadata as a ValueError."""
    try:
        canonical_json(cache.metadata)
        _validate_cache(cache)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Malformed cache metadata or arrays: {exc}") from exc


def _validate_cache(cache: StaticCache) -> None:
    """Reject incompatible schemas, lossy dtypes and inconsistent geometry."""
    arrays, meta = cache.arrays, cache.metadata
    if set(arrays) != ARRAY_NAMES:
        raise ValueError("Expected micro, static, y and decision_ts arrays only")
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported static-cache schema version")
    if meta.get("contrast") != "micro_vs_micro_plus_static_pd":
        raise ValueError("This schema supports only the static contrast")
    if meta.get("row_alignment") != "static_only_inner_join":
        raise ValueError("Static-only row alignment must be declared")
    cfg = meta["config"]
    if meta["config_sha256"] != json_sha256(cfg):
        raise ValueError("Configuration hash mismatch")
    if meta["provenance_kind"] not in {"raw_archive", "synthetic_test"}:
        raise ValueError("Unknown provenance kind")
    for key in ("sources", "raw_files"):
        if not isinstance(meta[key], dict) or not meta[key]:
            raise ValueError(f"Missing {key} provenance")
        for name, digest in meta[key].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name:
                raise ValueError("Provenance paths must be portable relative paths")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid SHA-256 provenance digest")
    if not isinstance(meta["environment"], dict) or not meta["environment"]:
        raise ValueError("Missing producer environment")
    ts = arrays["decision_ts"]
    if ts.dtype != np.dtype("<i8") or ts.ndim != 1 or ts.size < 2:
        raise ValueError("decision_ts must contain at least two int64 timestamps")
    if np.any(ts[1:] <= ts[:-1]):
        raise ValueError("Timestamps must be strictly increasing")
    n = len(ts)
    for name in ("micro", "static", "y"):
        a = arrays[name]
        expected_ndim = 1 if name == "y" else 2
        if a.dtype != np.dtype("<f8") or a.ndim != expected_ndim or a.shape[0] != n:
            raise ValueError(f"{name} must be row-aligned float64")
        if np.isinf(a).any():
            raise ValueError(f"{name} contains infinity")
    if arrays["y"].ndim != 1 or not np.isin(arrays["y"], [0.0, 1.0]).all():
        raise ValueError("Assembled labels must be finite binary values")
    for key in ("micro", "static"):
        a = arrays[key]
        names = meta["feature_names"][key]
        if a.ndim != 2 or a.shape[1] == 0 or a.shape[1] != len(names):
            raise ValueError(f"Invalid {key} feature names or shape")
        if len(set(names)) != len(names) or not all(isinstance(s, str) for s in names):
            raise ValueError("Feature names must be distinct strings")
    label = TailLabelConfig(**cfg["label"])
    step = label.grid_step_us
    durations = [step, label.horizon_us, label.delta_us, label.window_us]
    if any(type(x) is not int or x <= 0 for x in durations):
        raise ValueError("Label durations must be positive integers")
    if any(x % step for x in durations) or label.delta_us < label.horizon_us:
        raise ValueError("Invalid label durations")
    splitter = cfg["splitter"]
    if set(splitter) != {"train_days", "val_days", "test_days", "step_days"}:
        raise ValueError("Incomplete splitter configuration")
    if splitter["val_days"] != 0 or any(
        type(splitter[k]) is not int or splitter[k] <= 0
        for k in ("train_days", "test_days", "step_days")
    ):
        raise ValueError("Invalid walk-forward geometry")
    if cfg["model"] != model_config():
        raise ValueError("Cached model parameters differ from the default evaluator")
    ev = cfg["evaluation"]
    if ev != {
        "run_shuffle": True,
        "shuffle_seed": 0,
        "min_test_pos": 5,
        "min_train": 200,
    }:
        raise ValueError("Schema 1 uses the evaluator's registered default settings")
    span = meta["evaluation_span_us"]
    if span != [int(ts[0]), int(ts[-1]) + step]:
        raise ValueError("Evaluation span must match the registered runner convention")
    cal = meta["calibration"]
    if not np.isfinite(cal["theta"]) or cal["theta"] < 0 or cal["lag"] < 1:
        raise ValueError("Invalid frozen calibration")
    if cal["lag"] != cfg["window"]["embed_lag"]:
        raise ValueError("Calibration lag does not match window configuration")
    if (
        not cal["grid_start_us"]
        < cal["train_end_exclusive_us"]
        <= cal["grid_end_exclusive_us"]
    ):
        raise ValueError("Calibration interval is empty or outside the grid")
    first_test_us = (
        span[0] + (splitter["train_days"] + splitter["val_days"]) * 86_400_000_000
    )
    dependency_end = check_calibration_boundary(
        cal["grid_start_us"],
        cal["train_end_exclusive_us"],
        step,
        label.horizon_us,
        first_test_us,
    )
    if cal.get("return_dependency_end_us", dependency_end) != dependency_end:
        raise ValueError("Calibration return dependency metadata is inconsistent")
    dates = meta["requested_dates"]
    start, end, train_end = [
        datetime.strptime(dates[key], "%Y%m%d").replace(tzinfo=UTC)
        for key in ("start_inclusive", "end_inclusive", "train_end_exclusive")
    ]
    if not start < train_end <= end:
        raise ValueError("Invalid requested/calibration date interval")
    if int(train_end.timestamp() * 1_000_000) != cal["train_end_exclusive_us"]:
        raise ValueError("Calibration boundary does not match the recorded date")
    if meta["array_sha256"] != {k: _array_sha256(v) for k, v in arrays.items()}:
        raise ValueError("Array hash mismatch")


def write_cache(path: Path, arrays: dict[str, np.ndarray], metadata: dict) -> None:
    """Write a validated cache exclusively, preserving all matrix precision.

    Existing files are never replaced. Metadata must include explicit source,
    archive, calibration, configuration and environment provenance. The writer
    supplies the schema, configuration hash and array hashes.
    """
    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    meta = dict(metadata)
    meta.update(
        schema_version=SCHEMA_VERSION,
        config_sha256=json_sha256(meta["config"]),
        array_sha256={k: _array_sha256(v) for k, v in arrays.items()},
    )
    validate_cache(StaticCache(arrays, meta))
    encoded = canonical_json(meta)
    if len(encoded) > 1024**2:
        raise ValueError("Metadata exceeds 1 MiB")
    if sum(a.nbytes for a in arrays.values()) + len(encoded) > MAX_CACHE_BYTES:
        raise ValueError("Cache exceeds the schema's 256 MiB budget")
    try:
        with path.open("xb") as stream:
            try:
                np.savez_compressed(
                    stream, **arrays, metadata=np.frombuffer(encoded, dtype=np.uint8)
                )
            except BaseException:
                stream.close()
                path.unlink()
                raise
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite cache: {path}") from None


def read_cache(path: Path, *, max_bytes: int = MAX_CACHE_BYTES) -> StaticCache:
    """Read a bounded NPZ with no pickle and validate its complete contents."""
    with ZipFile(path) as archive:
        members = archive.infolist()
        expected = {f"{name}.npy" for name in ARRAY_NAMES | {"metadata"}}
        if len(members) != len(expected) or {i.filename for i in members} != expected:
            raise ValueError("Unexpected NPZ members (legacy caches are unsupported)")
        if sum(i.file_size for i in members) > max_bytes:
            raise ValueError("Uncompressed cache exceeds memory budget")
        for info in members:
            if info.filename == "metadata.npy" and info.file_size > 1024**2 + 4096:
                raise ValueError("Metadata exceeds 1 MiB")
            with archive.open(info) as member:
                version = np.lib.format.read_magic(member)
                if version != (1, 0):
                    raise ValueError("Only NPY version 1.0 is supported")
                shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                if dtype.hasobject or dtype.kind not in "fiu":
                    raise ValueError("Only numeric, non-object arrays are accepted")
                size = dtype.itemsize
                for extent in shape:
                    size *= extent
                if size != info.file_size - member.tell():
                    raise ValueError("NPY shape and member size disagree")
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["metadata"]
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise ValueError("Metadata must be a UTF-8 byte vector")
        meta = json.loads(raw.tobytes().decode("utf-8"))
        cache = StaticCache({k: archive[k] for k in ARRAY_NAMES}, meta)
    validate_cache(cache)
    return cache


def verify_sources(cache: StaticCache, repo: Path) -> None:
    """Require the local source files to match the producer's recorded hashes."""
    for name, digest in cache.metadata["sources"].items():
        path = (repo / name).resolve()
        if not path.is_relative_to(repo.resolve()) or not path.is_file():
            raise ValueError(f"Source file unavailable: {name}")
        if source_sha256(path) != digest:
            raise ValueError(f"Source hash mismatch: {name}")


def evaluate_cache(cache: StaticCache, *, model_factory=GBTBaseline):
    """Evaluate only micro versus micro+static with the shared purged harness."""
    validate_cache(cache)
    cfg = cache.metadata["config"]
    label = TailLabelConfig(**cfg["label"])
    pwf = PurgedWalkForward(
        WalkForwardSplitter(**cfg["splitter"]),
        label_lookahead_us=label_lookahead_us(label),
        embargo_us=label.horizon_us,
    )
    a = cache.arrays
    return evaluate_incremental(
        a["decision_ts"],
        a["y"],
        a["micro"],
        a["static"],
        pwf,
        *cache.metadata["evaluation_span_us"],
        model_factory=model_factory,
        **cfg["evaluation"],
    )
