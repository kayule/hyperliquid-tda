"""Run cache/log-based analyses in isolation and check a seeded reference.

The reference is a pre-review repository run, not the historical paper run.
No raw-dependent analyses are run. Saved paper artifacts remain untouched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QUICK = (
    "rq1_pd_redundancy",
    "paper2_combined",
    "paper2_hierarchical",
    "paper2_power",
    "paper2_review_checks",
)
FULL = (
    "rq1_pd_redundancy",
    "rq1_power_analysis",
    "rq1_labels_robustness",
    "rq1_c_sensitivity",
    "rq1_robustness",
    "make_pd_heatmap_figure",
    "make_headline_figure",
    "make_cascade_figure",
    "paper2_combined",
    "paper2_hierarchical",
    "paper2_power",
    "paper2_review_checks",
    "paper2_figures",
)


def same_csv(path, expected, tolerance):
    with path.open(newline="", encoding="utf-8") as handle:
        actual = list(csv.DictReader(handle))
    if len(actual) != len(expected):
        return False
    for a, b in zip(actual, expected):
        if a.keys() != b.keys():
            return False
        for key in a:
            if a[key] == b[key]:
                continue
            try:
                x, y = float(a[key]), float(b[key])
            except (TypeError, ValueError):
                return False
            if not (math.isnan(x) and math.isnan(y)) and not math.isclose(
                x, y, rel_tol=0, abs_tol=tolerance
            ):
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("quick", "full"), default="quick")
    parser.add_argument(
        "--output-dir", type=Path, default=REPO / "results" / "reproduction"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == REPO or any(
        output.is_relative_to(REPO / d)
        for d in (
            "src",
            "scripts",
            "tests",
            "collector",
            "docs",
            "paper",
            "paper2",
            "data",
            ".git",
            "env",
        )
    ):
        parser.error(
            "Choose an output directory outside source and historical artifacts"
        )
    output.mkdir(parents=True, exist_ok=True)
    reference = json.loads((REPO / "data/reproduction_reference.json").read_text())
    names = QUICK if args.suite == "quick" else FULL
    files = [
        p
        for d in ("src", "scripts", "docs", "paper", "paper2")
        for p in (REPO / d).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    files += list((REPO / "data/interim/rq1_hl").glob("*.parquet"))
    if (
        shutil.disk_usage(output).free
        < sum(p.stat().st_size for p in files) + 50_000_000
    ):
        parser.error("Insufficient space for the isolated analysis copy")
    report = {
        "suite": args.suite,
        "seed": reference["seed"],
        "environment": {
            name: version(name)
            for name in ("numpy", "scipy", "polars", "scikit-learn", "matplotlib")
        },
        "scripts": {},
        "outputs": {},
    }
    report["source_sha256"] = {
        p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.suffix == ".py"
    }
    selected_outputs = {
        relative: expected
        for relative, expected in reference["outputs"].items()
        if args.suite == "full" or relative == "docs/rq1_pd_redundancy.csv"
    }
    failed = False
    with tempfile.TemporaryDirectory(prefix="reproduce-", dir=output) as temp:
        work = Path(temp)
        for path in files:
            dest = work / path.relative_to(REPO)
            dest.parent.mkdir(parents=True, exist_ok=True)
            # A producer must create its output; never validate a saved copy.
            if path.relative_to(REPO).as_posix() not in selected_outputs:
                shutil.copyfile(path, dest)
        for name in names:
            code = (
                "import runpy,sys,numpy as np;np.random.seed(12345);"
                "sys.argv=[sys.argv[1]];"
                "runpy.run_path(sys.argv[0],run_name='__main__')"
            )
            with (output / f"{name}.stdout").open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    [sys.executable, "-c", code, f"scripts/{name}.py"],
                    cwd=work,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONIOENCODING": "utf-8",
                        "MPLBACKEND": "Agg",
                    },
                    check=False,
                )
            # Replace the disposable workspace path in logs before deleting it.
            logpath = output / f"{name}.stdout"
            text = (
                logpath.read_text(encoding="utf-8")
                .replace(str(work), "<run>")
                .replace(work.as_posix(), "<run>")
            )
            logpath.write_text(text, encoding="utf-8")
            report["scripts"][name] = proc.returncode
            failed |= proc.returncode != 0
            print(f"{name}: exit {proc.returncode}", flush=True)
            if proc.returncode:
                break
        producer_failed = failed
        for relative, expected in selected_outputs.items():
            path = work / relative
            # Only compare outputs if all selected producers completed.
            if producer_failed:
                report["outputs"][relative] = "not checked: a producer failed"
                continue
            if not path.is_file():
                report["outputs"][relative] = "FAIL: producer did not write output"
                failed = True
                continue
            dest = output / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            if expected["kind"] == "csv":
                passed = same_csv(
                    path, expected["rows"], expected["absolute_tolerance"]
                )
            elif version("matplotlib") == reference["figure_matplotlib"]:
                passed = (
                    hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]
                )
            else:
                report["outputs"][relative] = (
                    "generated; pixel comparison skipped (Matplotlib differs)"
                )
                continue
            report["outputs"][relative] = "PASS" if passed else "FAIL"
            failed |= not passed
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{'FAIL' if failed else 'PASS'}: selected checks; see {output / 'report.json'}"
    )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
