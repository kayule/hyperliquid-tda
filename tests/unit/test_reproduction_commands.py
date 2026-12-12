"""Regression checks for fresh outputs and failed analysis subprocesses."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("produces_output", [True, False])
def test_reproduction_requires_fresh_output(tmp_path, monkeypatch, produces_output):
    runner = load_script("reproduce")
    for folder in ("src", "scripts", "docs", "paper", "paper2", "data/interim/rq1_hl"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    relative = "docs/rq1_pd_redundancy.csv"
    (tmp_path / relative).write_text("score\n1.0\n")
    reference = {
        "seed": 12345,
        "outputs": {
            relative: {
                "kind": "csv",
                "rows": [{"score": "1.0"}],
                "absolute_tolerance": 1e-9,
            }
        },
    }
    (tmp_path / "data/reproduction_reference.json").write_text(json.dumps(reference))
    monkeypatch.setattr(runner, "REPO", tmp_path)
    monkeypatch.setattr(runner, "QUICK", ("rq1_pd_redundancy",))
    monkeypatch.setattr(runner.sys, "argv", ["reproduce.py"])

    def run(_cmd, *, cwd, **_kwargs):
        output = cwd / relative
        assert not output.exists()
        if produces_output:
            output.write_text("score\n1.0\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    assert runner.main() == (0 if produces_output else 1)
    assert (tmp_path / relative).read_text() == "score\n1.0\n"


@pytest.mark.parametrize("exit_code,write_output", [(0, True), (1, True), (0, False)])
def test_multifold_promotes_only_successful_outputs(
    tmp_path, monkeypatch, exit_code, write_output
):
    runner = load_script("rq1_multifold")
    monkeypatch.setattr(runner, "FOLDS", [("20260601", "20260606")])

    def call(command, **_kwargs):
        target = Path(command[command.index("--output") + 1])
        assert target.parent == tmp_path
        if write_output:
            target.write_text("result\n1\n")
        return exit_code

    monkeypatch.setattr(runner.subprocess, "call", call)
    expected = exit_code == 0 and write_output
    assert runner.run_folds(["BTC"], out_dir=tmp_path) is expected
    assert (tmp_path / "BTC_20260601.csv").exists() is expected
    assert not list(tmp_path.glob("*.pending.csv"))


def test_raw_day_ignores_historical_cache(tmp_path, monkeypatch):
    runner = load_script("rq1_hl")
    monkeypatch.setattr(runner, "CACHE", tmp_path)
    cache = tmp_path / "BTC_19700101.parquet"
    pl.DataFrame({"value": [99]}).write_parquet(cache)
    before = cache.read_bytes()
    loader = SimpleNamespace(
        day_files=lambda *_: [],
        load_book_snapshots=lambda *_: [0] * 100,
        load_trades=lambda *_: [0] * 100,
    )
    frame = pl.DataFrame({"value": [0]})
    monkeypatch.setattr(runner, "derive_bbo", lambda _: frame)
    monkeypatch.setattr(runner, "simulate_maker_fills", lambda *a, **k: frame)
    monkeypatch.setattr(runner, "apply_albers_label_eventtime", lambda x: x)
    monkeypatch.setattr(runner, "compute_albers_l1_features", lambda _b, _t, f: f)
    monkeypatch.setattr(runner, "compute_order_flow_features", lambda _t, f: f)
    monkeypatch.setattr(runner, "compute_session_features", lambda f: f)
    monkeypatch.setattr(
        runner,
        "pd_feats_for_fills",
        lambda f, _s, _t, z, _fz: f.with_columns(pl.lit(z[0][0]).alias("value")),
    )
    for value in (1, 2):
        z = (np.full(3, value), np.ones(3))
        result, *_ = runner.process_day(loader, "BTC", 0, None, z, z)
        assert result["value"][0] == value
    assert cache.read_bytes() == before


def test_raw_window_requires_all_requested_days(monkeypatch, capsys):
    runner = load_script("rq1_hl")
    loader = SimpleNamespace(
        day_files=lambda *_: [
            Path(f"hl_202606{day:02d}.jsonl.gz") for day in (1, 2, 4, 5, 6)
        ]
    )
    monkeypatch.setattr(runner, "AegisLoader", lambda **_: loader)
    monkeypatch.setattr(runner.sys, "argv", ["rq1_hl.py"])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert "Missing required day inputs: 20260603" in capsys.readouterr().err


def test_insufficient_raw_day_cannot_complete_fold(tmp_path, monkeypatch, capsys):
    runner = load_script("rq1_hl")
    loader = SimpleNamespace(
        day_files=lambda *_: [
            Path(f"hl_202606{day:02d}.jsonl.gz") for day in range(1, 7)
        ]
    )
    monkeypatch.setattr(runner, "AegisLoader", lambda **_: loader)
    monkeypatch.setattr(
        runner, "process_day", lambda *_: (pl.DataFrame(), None, None, None)
    )
    output = tmp_path / "result.csv"
    monkeypatch.setattr(runner.sys, "argv", ["rq1_hl.py", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert "insufficient data" in capsys.readouterr().err
    assert not output.exists()


def test_historical_cache_rejects_alternate_window(monkeypatch, capsys):
    runner = load_script("rq1_hl")
    monkeypatch.setattr(
        runner.sys, "argv", ["rq1_hl.py", "--cache-only", "--start", "20260602"]
    )
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert "requires June 1-6" in capsys.readouterr().err


def test_multifold_does_not_skip_unverified_existing_result(tmp_path, monkeypatch):
    runner = load_script("rq1_multifold")
    monkeypatch.setattr(runner, "FOLDS", [("20260601", "20260606")])
    path = tmp_path / "BTC_20260601.csv"
    path.write_text("old potentially incomplete result")
    with pytest.raises(FileExistsError, match="fresh --output-dir"):
        runner.run_folds(["BTC"], out_dir=tmp_path)
    assert path.read_text() == "old potentially incomplete result"


@pytest.mark.parametrize(
    "missing", ["hl_20260504.jsonl.gz", "hl_20260504.late.jsonl.gz"]
)
@pytest.mark.parametrize("script", ["rq1_hl", "paper2_dump_matrices"])
def test_split_day_missing_component_rejected(
    tmp_path, monkeypatch, capsys, missing, script
):
    runner = load_script(script)
    names = [f"hl_202605{day:02d}.jsonl.gz" for day in range(2, 8)] + [
        "hl_20260504.late.jsonl.gz"
    ]
    for name in names:
        if name != missing:
            (tmp_path / name).write_bytes(b"")
    monkeypatch.setenv("AEGIS_ROOT", str(tmp_path))
    if script == "rq1_hl":
        monkeypatch.setattr(runner, "AEGIS_ROOT", tmp_path)
        extra = []
    else:
        extra = ["--train-end", "20260505", "--raw-root", str(tmp_path), "--generate"]
    monkeypatch.setattr(
        runner.sys, "argv", [script, "--start", "20260502", "--end", "20260507", *extra]
    )
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert missing in captured.err + captured.out


def test_split_day_complete_and_other_day_requirements():
    from tda_reversals.data.aegis_loader import missing_archive_files

    files = [Path("hl_20260504.jsonl.gz"), Path("hl_20260504.late.jsonl.gz")]
    assert missing_archive_files(files, ["20260504"]) == []
    assert missing_archive_files([Path("hl_20260505.jsonl.gz")], ["20260505"]) == []
    assert missing_archive_files([], ["20260505"]) == ["hl_20260505.jsonl.gz"]
