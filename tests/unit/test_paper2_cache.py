"""Bounded synthetic checks for lossless Paper 2 static cache evaluation."""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.baselines import GBTBaseline
from tda_reversals.paper2.cache import (
    ARRAY_NAMES,
    canonical_json,
    check_calibration_boundary,
    evaluate_cache,
    file_sha256,
    model_config,
    read_cache,
    source_sha256,
    verify_sources,
    write_cache,
)
from tda_reversals.paper2.evaluation import evaluate_incremental
from tda_reversals.paper2.purged_cv import PurgedWalkForward
from tda_reversals.paper2.tail_label import TailLabelConfig, label_lookahead_us

REPO = Path(__file__).resolve().parents[2]
DAY = 86_400_000_000


@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    ts = np.arange(480, dtype=np.int64) * (DAY // 120)
    x = rng.normal(size=(480, 2))
    x[0, 0] = 1.0 + 2.0**-40  # must survive a round trip without float32 rounding
    x[2, 1] = np.nan
    arrays = {
        "decision_ts": ts,
        "micro": x,
        "static": rng.normal(size=(480, 3)),
        "y": (rng.random(480) < 0.3).astype(np.float64),
    }
    label = TailLabelConfig(
        grid_step_us=DAY // 120,
        horizon_us=DAY // 120,
        embargo_us=DAY // 120,
        pred_window_us=DAY // 120,
    )
    metadata = {
        "contrast": "micro_vs_micro_plus_static_pd",
        "row_alignment": "static_only_inner_join",
        "provenance_kind": "synthetic_test",
        "sources": {"synthetic.py": "a" * 64},
        "raw_files": {"synthetic.jsonl.gz": "b" * 64},
        "environment": {"synthetic": "unit test, not a research artifact"},
        "coin": "SYNTHETIC",
        "requested_dates": {
            "start_inclusive": "19700101",
            "end_inclusive": "19700104",
            "train_end_exclusive": "19700102",
        },
        "evaluation_span_us": [0, 4 * DAY],
        "feature_names": {"micro": ["a", "b"], "static": ["s1", "s2", "s3"]},
        "calibration": {
            "lag": 1,
            "theta": 0.01,
            "grid_start_us": 0,
            "grid_end_exclusive_us": 4 * DAY,
            "train_end_exclusive_us": DAY,
        },
        "config": {
            "model": model_config(),
            "label": asdict(label),
            "window": {"embed_lag": 1},
            "splitter": {
                "train_days": 2,
                "val_days": 0,
                "test_days": 1,
                "step_days": 1,
            },
            "evaluation": {
                "run_shuffle": True,
                "shuffle_seed": 0,
                "min_test_pos": 5,
                "min_train": 200,
            },
        },
    }
    return arrays, metadata


def test_lossless_round_trip_and_no_overwrite(tmp_path, sample):
    arrays, meta = sample
    path = tmp_path / "sample.npz"
    write_cache(path, arrays, meta)
    cache = read_cache(path)
    for key in ARRAY_NAMES:
        np.testing.assert_array_equal(cache.arrays[key], arrays[key])
        assert cache.arrays[key].dtype == arrays[key].dtype
    assert cache.arrays["micro"][0, 0] != np.float32(arrays["micro"][0, 0])
    with pytest.raises(FileExistsError):
        write_cache(path, arrays, meta)


def test_cached_and_direct_evaluation_match(tmp_path, sample):
    arrays, meta = sample
    path = tmp_path / "sample.npz"
    write_cache(path, arrays, meta)
    label = TailLabelConfig(**meta["config"]["label"])
    folds = PurgedWalkForward(
        WalkForwardSplitter(2, 0, 1, 1), label_lookahead_us(label), label.horizon_us
    )
    factory = partial(GBTBaseline, max_iter=7, min_samples_leaf=5)
    with threadpool_limits(limits=1):
        direct = evaluate_incremental(
            arrays["decision_ts"],
            arrays["y"],
            arrays["micro"],
            arrays["static"],
            folds,
            0,
            4 * DAY,
            model_factory=factory,
        )
        cached = evaluate_cache(read_cache(path), model_factory=factory)
    assert len(cached.folds) == 2
    assert asdict(cached) == asdict(direct)


@pytest.mark.parametrize(
    "problem", ["float32", "unsorted", "labels", "shape", "span", "step"]
)
def test_reject_invalid_matrices_and_geometry(tmp_path, sample, problem):
    arrays, meta = copy.deepcopy(sample)
    if problem == "float32":
        arrays["micro"] = arrays["micro"].astype(np.float32)
    elif problem == "unsorted":
        arrays["decision_ts"][1] = arrays["decision_ts"][0]
    elif problem == "labels":
        arrays["y"][0] = np.nan
    elif problem == "shape":
        arrays["static"] = arrays["static"][:-1]
    elif problem == "span":
        meta["evaluation_span_us"][1] += 1
    else:
        meta["config"]["splitter"]["step_days"] = 0
    with pytest.raises(ValueError):
        write_cache(tmp_path / "bad.npz", arrays, meta)


def test_detect_tampered_array_and_configuration(tmp_path, sample):
    arrays, meta = sample
    path = tmp_path / "sample.npz"
    write_cache(path, arrays, meta)
    cache = read_cache(path)
    for target in ("arrays", "config"):
        changed = copy.deepcopy(cache)
        if target == "arrays":
            changed.arrays["micro"][0, 0] += 1
        else:
            changed.metadata["config"]["splitter"]["train_days"] = 3
        bad = tmp_path / f"bad_{target}.npz"
        np.savez(
            bad,
            **changed.arrays,
            metadata=np.frombuffer(canonical_json(changed.metadata), dtype=np.uint8),
        )
        with pytest.raises(ValueError, match="hash mismatch"):
            read_cache(bad)


def test_source_hash_verification_and_resource_bound(tmp_path, sample):
    arrays, meta = sample
    source = tmp_path / "synthetic.py"
    source.write_text("# synthetic fixture\n", encoding="utf-8")
    meta["sources"] = {source.name: source_sha256(source)}
    path = tmp_path / "sample.npz"
    write_cache(path, arrays, meta)
    cache = read_cache(path)
    verify_sources(cache, tmp_path)
    source.write_text("# changed fixture\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Source hash mismatch"):
        verify_sources(cache, tmp_path)
    with pytest.raises(ValueError, match="memory budget"):
        read_cache(path, max_bytes=100)


def test_reject_legacy_and_object_archives(tmp_path, sample):
    path = tmp_path / "legacy.npz"
    np.savez(path, micro=np.zeros((1, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="legacy"):
        read_cache(path)
    arrays, _ = sample
    np.savez(path, **arrays, metadata=np.array([{"unsafe": "object"}], dtype=object))
    with pytest.raises(ValueError, match="non-object"):
        read_cache(path)


def _producer():
    spec = importlib.util.spec_from_file_location(
        "paper2_cache_producer", REPO / "scripts/paper2_dump_matrices.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_preflight_refuses_before_raw_load(tmp_path):
    producer = _producer()
    raw = tmp_path / "tiny.gz"
    raw.write_bytes(b"not opened")
    args = SimpleNamespace(max_input_mib=0, max_expanded_mib=1)
    with pytest.raises(ValueError, match="Compressed input exceeds"):
        producer._preflight([raw], args, tmp_path)


def test_synthetic_raw_producer_metadata(tmp_path, monkeypatch):
    producer = _producer()
    start_ms = int(datetime(2026, 1, 1, 23, 59, 10, tzinfo=UTC).timestamp() * 1000)
    files = [tmp_path / f"hl_{date}.jsonl.gz" for date in ("20260101", "20260102")]
    frames = [[], []]
    for i in range(140):
        mid = 100 + 0.02 * np.sin(i / 7)
        levels = [
            [{"px": str(mid - 0.01), "sz": str(2 + i % 5), "n": 2}],
            [{"px": str(mid + 0.01), "sz": str(3 + i % 3), "n": 3}],
        ]
        frames[int(i >= 50)].append(
            json.dumps(
                {
                    "channel": "l2Book",
                    "data": {
                        "coin": "BTC",
                        "time": start_ms + 1000 * i,
                        "levels": levels,
                    },
                }
            )
        )
        frames[int(i >= 50)].append(
            json.dumps(
                {
                    "channel": "trades",
                    "data": [
                        {
                            "coin": "BTC",
                            "time": start_ms + 1000 * i,
                            "px": str(mid),
                            "sz": "1",
                            "side": "B",
                        }
                    ],
                }
            )
        )
    for path, rows in zip(files, frames):
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write("\n".join(rows) + "\n")
    # Tiny synthetic input only: isolate these tests from host disk/RAM pressure.
    monkeypatch.setattr(
        producer.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * 1024**3)
    )
    monkeypatch.setattr(producer, "_available_memory", lambda: 8 * 1024**3)
    args = SimpleNamespace(
        raw_root=tmp_path,
        grid_sec=1,
        horizon_sec=2,
        window_steps=60,
        embed_dim=2,
        stride=3,
        train_days=14,
        test_days=5,
        step_days=5,
        train_end="20260102",
        start="20260101",
        end="20260102",
        max_input_mib=1,
        max_expanded_mib=1,
    )
    path = producer.dump("BTC", args, tmp_path / "output", files)
    cache = read_cache(path)
    assert cache.metadata["raw_files"] == {p.name: file_sha256(p) for p in files}
    assert cache.metadata["calibration"]["selected_grid_count"] == 50
    assert (
        cache.metadata["calibration"]["train_end_exclusive_us"]
        == start_ms * 1000 + 50_000_000
    )
    assert cache.metadata["row_alignment"] == "static_only_inner_join"
    assert cache.arrays["micro"].dtype == np.float64
    assert cache.arrays["static"].dtype == np.float64
    verify_sources(cache, REPO)


def test_reject_incomplete_provenance(tmp_path, sample):
    arrays, meta = sample
    del meta["calibration"]
    with pytest.raises(ValueError, match="Malformed cache"):
        write_cache(tmp_path / "incomplete.npz", arrays, meta)


@pytest.mark.parametrize("has_positives", [True, False])
def test_static_cache_cli_with_default_model(
    tmp_path, sample, monkeypatch, capsys, has_positives
):
    arrays, meta = sample
    source = REPO / "scripts/paper2_from_cache.py"
    meta["sources"] = {"scripts/paper2_from_cache.py": source_sha256(source)}
    if not has_positives:
        arrays["y"][:] = 0
    path = tmp_path / "synthetic.npz"
    write_cache(path, arrays, meta)
    spec = importlib.util.spec_from_file_location("cache_runner_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.sys, "argv", [str(source), str(path)])
    with threadpool_limits(limits=1):
        assert module.main() == (0 if has_positives else 2)
    captured = capsys.readouterr()
    output = captured.out
    assert "Static contrast only" in output
    assert "provenance_kind=synthetic_test" in output
    assert ("folds=2" if has_positives else "folds=0") in output
    if not has_positives:
        assert "No eligible folds" in captured.err


def test_inspection_never_loads_raw(tmp_path, monkeypatch, capsys):
    module = _producer()
    monkeypatch.setattr(
        module.sys,
        "argv",
        [
            "paper2_dump_matrices.py",
            "--start",
            "20260101",
            "--end",
            "20260102",
            "--train-end",
            "20260102",
            "--raw-root",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "not-created"),
        ],
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Inspection attempted raw generation")

    monkeypatch.setattr(module, "dump", fail_if_called)
    assert module.main() == 0
    assert "Inspection only" in capsys.readouterr().out
    assert not (tmp_path / "not-created").exists()


@pytest.mark.parametrize("resource", ["disk", "memory", "expanded"])
def test_preflight_resource_guards(tmp_path, monkeypatch, resource):
    producer = _producer()
    raw = tmp_path / "small.gz"
    with gzip.open(raw, "wb") as stream:
        stream.write(b"synthetic\n" * 10)
    monkeypatch.setattr(
        producer.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=0 if resource == "disk" else 2 * 1024**3),
    )
    monkeypatch.setattr(
        producer,
        "_available_memory",
        lambda: 0 if resource == "memory" else 8 * 1024**3,
    )
    args = SimpleNamespace(
        max_input_mib=1, max_expanded_mib=0 if resource == "expanded" else 1
    )
    with pytest.raises(ValueError):
        producer._preflight([raw], args, tmp_path)


def test_source_digest_survives_checkout_line_endings(tmp_path):
    source = tmp_path / "source.py"
    source.write_bytes(b"x = 1\r\ny = 2\r\n")
    digest = source_sha256(source)
    source.write_bytes(b"x = 1\ny = 2\n")
    assert source_sha256(source) == digest
    source.write_bytes(b"x = 9\ny = 2\n")
    assert source_sha256(source) != digest


@pytest.mark.parametrize(
    "train_end,horizon", [(3 * DAY, 1), (2 * DAY, 1), (2 * DAY - 1, 2)]
)
def test_calibration_rejects_test_overlap(train_end, horizon):
    with pytest.raises(ValueError, match="Calibration overlaps"):
        check_calibration_boundary(0, train_end, 1, horizon, 2 * DAY)


def test_cache_rejects_calibration_inside_test(tmp_path, sample):
    arrays, meta = sample
    meta["calibration"]["train_end_exclusive_us"] = 3 * DAY
    meta["requested_dates"]["train_end_exclusive"] = "19700104"
    with pytest.raises(ValueError, match="Calibration overlaps"):
        write_cache(tmp_path / "overlap.npz", arrays, meta)


def test_calibration_keeps_forward_endpoint_before_test():
    assert check_calibration_boundary(0, DAY, 1, 30, DAY + 60) == DAY + 29
