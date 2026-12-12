# Protocol materials and saved results

## Pre-registration records

| File | Contents |
|---|---|
| `prereg_anchor.txt` | Paper 1 anchor (2026-06-11): the registered commit and the SHA-256 of the three protocol documents |
| `prereg_anchor.txt.ots` | OpenTimestamps proof for that file |
| `paper2_prereg_anchor.txt` | Paper 2 anchor (2026-06-20): the registered commit and the SHA-256 of the frozen plan |
| `paper2_prereg_anchor.txt.ots` | OpenTimestamps proof for that file |
| `paper2_zigzag_ofi_plan.md` | Paper 2 frozen protocol, byte-for-byte the anchored version |
| `paper2_registration.txt` | Paper 2 registration record (OSF [10.17605/OSF.IO/6GBKD](https://doi.org/10.17605/OSF.IO/6GBKD)) and its list of deviations |

### How to check them

```
sha256sum docs/prereg_anchor.txt docs/paper2_prereg_anchor.txt docs/paper2_zigzag_ofi_plan.md
```

The expected values are

```
6b72158dfcb895563a65204f986355a31f6a5d10877a79cab21cb02f449f0e61  docs/prereg_anchor.txt
1c828bbef69b6e9cfd4545fd6f9289a5b4b8363c4fd33fa26140725cc1fb5128  docs/paper2_prereg_anchor.txt
16735105093a9c946f28becaf26d02576413b24db4a06b9a6a2f95aea70ac796  docs/paper2_zigzag_ofi_plan.md
```

The papers print the first and third in shortened form (`6b72158…49f0e61` in
Paper 1, `16735105…70ac796` in Paper 2). Then check the timestamps:

```
pip install opentimestamps-client
ots verify docs/prereg_anchor.txt.ots
ots verify docs/paper2_prereg_anchor.txt.ots
```

`ots verify` needs a Bitcoin node. `ots info <file>.ots` can inspect the proof
without one, but displaying a block height is not verification. Independent
verification must check the hash-operation path from the anchor bytes to the
attested Bitcoin block's Merkle root, and the block's membership in the chain. On Windows, run
`python scripts/ots_win.py` in place of `ots` (it works around how
python-bitcoinlib finds OpenSSL there). The proofs resolve to these blocks:

| Anchor | Earliest Bitcoin block | Block time (UTC) |
|---|---|---|
| Paper 1 | 953283 | 2026-06-11 20:58 |
| Paper 2 | 954731 | 2026-06-21 18:38 |

These proofs establish existence of the committed content no later than its
attested block, subject to the cryptographic and chain-verification assumptions.
They do not prove authorship, the date of first data inspection, absence of prior
experiments, or execution of the registered code. A hash of an unavailable file
cannot let a reader inspect that file. See [PROVENANCE.md](PROVENANCE.md).

Notes:

- The proofs were made when each anchor was written, as calendar receipts. They
  were completed with their Bitcoin attestations (`ots upgrade`) on 2026-12-08;
  upgrading adds the block path without changing what is attested.
- The commits named in the anchors belong to the development history, which is
  not part of this repository (it starts from a fresh history). The file hashes
  are what a reader can check directly.
- The three Paper 1 protocol documents hashed in `prereg_anchor.txt` are part of
  the OSF registration [10.17605/OSF.IO/WY2Q9](https://doi.org/10.17605/OSF.IO/WY2Q9),
  embargoed until 2029-06-15. They also describe development work on a third-party
  dataset that cannot be redistributed, so they are not included. Paper 1 lists
  its protocol deviations in the paper. These unavailable documents limit
  independent verification of the full Paper 1 registration.
- The Paper 2 registration record describes its OSF status as embargoed. A
  sign-in redirect alone does not establish an embargo or its end date. The
  anchored Paper 2 plan is included here regardless of OSF access; the dated
  addendum to `paper2_registration.txt` records the later documentation updates.

## Where each result comes from

The CSV and log files here are historical outputs. Use `python scripts/reproduce.py
--suite full` from the repository root to regenerate cache/log-based results in
isolation. Directly invoking legacy table/figure scripts still writes into
`docs/`, `paper/figures/` or `docs/figures/`; `rq1_hl.py` and `rq1_multifold.py`
now default to `results/`. Scripts
marked "raw data" need the archive described in `data/README.md`. The others run
from the included day-cache or from the saved logs in this folder;
`make_cascade_figure.py` draws a diagram and reads no data.

### Paper 1

| Item in the paper | Script | Saved output |
|---|---|---|
| Table 1, Hyperliquid rows | `pd_flow_validation_hl.py` (raw data) | `pd_flow_validation_hl.log`, `pd_flow_validation_hl_20260428_20260429.csv` |
| Table 1, Binance development rows | not reproducible here (development dataset not redistributed) | |
| Tables 2 and 6 | `rq1_hl.py` (raw data, or `--cache-only` for June 1–6) | `rq1_hl_{coin}.csv`, `rq1_hl_{coin}.log`; gradient-boosting check (`--clf gbt`): `rq1_hl_{coin}_gbt.csv` |
| Table 3 | `rq1_c_sensitivity.py` | `rq1_c_sensitivity.csv`, `.log` |
| Table 4 | `rq1_labels_robustness.py` | `rq1_labels_robustness.csv`, `.log` |
| Table 5 | `rq1_multifold.py` (raw data) | `rq1_multifold/` |
| Table 7 | `rq1_pd_redundancy.py` | `rq1_pd_redundancy.csv`, `.log` |
| Figure 1 | `make_cascade_figure.py` | `paper/figures/fig_cascade.*` |
| Figure 2 | `make_betti_dynamics_figure.py` (raw data) | `paper/figures/fig_betti_dynamics.*` |
| Figure 3 | `make_flow_cloud_figure.py` (raw data) | `paper/figures/fig_flow_cloud.*` |
| Figures 4, 5 and 7 | `make_paper_figures.py` (raw data) | `paper/figures/fig_roc.*`, `fig_mde.*`, `fig_pd_examples.*` |
| Power analysis behind Figure 5 | `rq1_power_analysis.py` | `rq1_power_analysis.csv`, `.log` |
| Figure 6 | `make_pd_heatmap_figure.py` | `paper/figures/fig_pd_heatmap.*` |
| Five-symbol summary figure (in the source package, not cited in the text) | `make_headline_figure.py` | `paper/figures/fig_headline.*` |
| Construction cascade: PD_path on Hyperliquid | `pd_path_hl_validation.py`, `pd_path_hl_formulations.py` (raw data) | `pd_path_hl_validation_*.csv`, `pd_path_hl_formulations_20260428_20260429.csv` |
| Construction cascade: PD_book probe | `pd_book_validation.py` (raw data) | `pd_book_validation_{btc,eth}.csv`, `.log` |
| H1 suppression, coordinate ablation | `pd_flow_coord_shuffle.py` (raw data) | `pd_flow_coord_shuffle_20260428_20260429.csv` |
| Supplementary DeLong test on PD_path | `pd_path_delong.py` (raw data) | printed only |
| Block bootstrap, equivalence test, fills-only check | `rq1_robustness.py` | printed only |

### Paper 2

Computing the zigzag features needs dionysus (Linux or WSL). The load-once
batteries were run on a machine with 32 GB of memory.

| Item in the paper | Script | Saved output |
|---|---|---|
| Table 1 and Table 6 | `paper2_eval.py` (raw data) | `paper2_eval_{btc,eth,sol}_full.log` |
| Table 3 and Figure 2 (time-shift placebo) | `paper2_eval.py --time-shift-steps ...` (raw data), then `paper2_figures.py` | `paper2_negctrl_{btc,eth,sol}.log`, `figures/fig1_negcontrol_shift_profile.*` |
| Table 2 and Figure 1 (cross-asset consolidation) | `paper2_combined.py`, `paper2_hierarchical.py`, `paper2_figures.py` | computed from the placebo logs; `figures/fig2_replication_forest.*` |
| Figure 3 (power) | `paper2_power.py` | `figures/fig3_power_curves.*` |
| Cross-asset robustness checks | `paper2_review_checks.py` | computed from the placebo logs |
| Go/no-go probe before the registered test | `paper2_probe.py`, `paper2_probe_confound.py` (raw data) | `paper2_probe_btc.log`, `paper2_probe_confound_btc.log` |
| Prefix-invariance audit | `paper2_prefix_audit.py` (raw data) | `paper2_prefix_audit.log` |
| GARCH baseline, feature importance, up/down tails | `paper2_followup2.py` (raw data) | `paper2_followup2.log` |
| HAR realized-volatility baseline | `paper2_har_baseline.py` (raw data) | `paper2_har_baseline.log` |
| Multi-scale zigzag | `paper2_multieps_zigzag.py` (raw data) | `paper2_multieps_zigzag.log` |
| Persistence images and landscapes | `paper2_rich_vec.py` (raw data) | `paper2_rich_vec.log` |
| Coarser grids, 2H embargo, BTC frame/window sweep | `paper2_battery_driver.py` (raw data) | `paper2_battery2.log` (BTC and ETH), `paper2_coarsen_btc_g2.log`, `paper2_coarsen_btc_g5.log` |
| 56-day extension (not used) | `paper2_eval.py` (raw data) | `paper2_eval_{btc,eth,sol}_56d.log` |

The original run logs of several Paper 2 analyses are not included: Table 4 (horizons),
Table 5 (economic significance), the estimator-sensitivity and sequence-model
checks (`paper2_bucketC.py`, raw data), the richer-baseline check
(`paper2_rich_baseline.py`), the ablations (`paper2_ablations.py`), and SOL in
the coarsening battery. The scripts are included, but their presence does not
establish numerical agreement with the published cells. Any new rerun should be
saved separately with its command, code version, environment, input hashes and
comparison against the paper; it must not be presented as a recovered original log.

`paper2_robust.py` and `paper2_info_ceiling.py` hold the shared loading and
scoring code that the batteries import. `paper2_dump_matrices.py` saves the
microstructure and static-persistence matrices, labels and decision timestamps
to lossless `.npz` files with source, input and calibration metadata. The current
schema does not contain sequence-model OFI windows. No such matrices are included in this
snapshot. Generating them first requires the raw archive. The export omits the
zigzag block and cannot by itself reproduce the registered dynamic contrast.
`paper2_bucketC.py` currently loads raw data directly; it does not consume these
exports.

Some saved logs contained machine-specific path prefixes; those were replaced by
`<repo>`, `<home>`, `<site-packages>` or `<AEGIS_ROOT>`, and logs written in
UTF-16 were converted to UTF-8. Nothing else in them was changed.

### Paper 2 Tables 4 and 5: rerun recipes

Run from the repository root in Bash (Linux or WSL), with `AEGIS_ROOT` pointing
to the separately obtained archive and the required dependencies installed.
These are exploratory analyses. The commands below have not been executed as
part of this documentation correction. The full supplementary battery is
memory-intensive; its historical execution used a 32 GB machine.

Table 4's 5 s and 300 s columns use `paper2_robust.py`. Its 30 s column is the
registered static-over-baseline contrast in `paper2_eval_{coin}_full.log`.
The following runs one coin and horizon at a time and saves new logs separately:

```bash
mkdir -p results/reruns
set -o pipefail
for coin in BTC ETH SOL; do
    for horizon in 5 300; do
        PYTHONPATH=src python3 scripts/paper2_robust.py --mode robust \
            --coin "$coin" --horizon-sec "$horizon" --stride 60 \
            --start 20260427 --end 20260612 --train-end 20260511 \
            --train-days 14 --test-days 5 --step-days 5 --i-am-exploratory \
            2>&1 | tee "results/reruns/table4_${coin}_${horizon}s.log" || exit 1
    done
done
```

Table 5 is the economic-significance section of `paper2_bucketC.py`; the same
command also runs estimator-sensitivity and sequence-model checks. Install the
`supplementary` extra for these additional models:

```bash
python3 -m pip install -e ".[supplementary]"
mkdir -p results/reruns
set -o pipefail
PYTHONPATH=src python3 scripts/paper2_bucketC.py --coins BTC,ETH,SOL \
    --start 20260427 --end 20260612 --train-end 20260511 \
    --grid-sec 1 --horizon-sec 30 --window-steps 60 --embed-dim 3 --stride 60 \
    --train-days 14 --test-days 5 --step-days 5 --i-am-exploratory \
    2>&1 | tee results/reruns/table5_and_supplementary.log
```

### Reading historical logs

`rq1_hl_btc.log` and `rq1_hl_eth.log` contain PowerShell `NativeCommandError`
wrappers around NumPy `RuntimeWarning` messages on stderr. A wrapper alone is
not evidence that the process terminated unsuccessfully; these logs continue
with analysis output. Conversely, a printed result alone does not prove that
all steps completed. Preserve the warnings and record exit codes for new runs.

The `[bits]` labels in `paper2_battery2.log` are historical mislabels: the
information quantities computed with natural logarithms are in **nats**. Divide
by `ln(2)` to convert them to bits; dimensionless ratios do not change. The saved
log is preserved rather than rewritten. See [PROVENANCE.md](PROVENANCE.md) for
other differences between current code and historical artifacts.

### Current output paths and cached evaluation

`rq1_hl.py --output PATH` writes directly to a chosen CSV; its default is
`results/rq1/`. `rq1_multifold.py --output-dir PATH` writes fold-specific files
there directly, checks child exit codes and promotes only completed output.
It no longer copies through `docs/rq1_hl_{coin}.csv`. To aggregate the saved
historical folds, first copy `docs/rq1_multifold/` into a separate results
folder and pass that folder with `--aggregate-only --output-dir`.

Paper 2 cache generation is an explicit, resource-intensive step. Inspection
is the default:

```bash
python scripts/paper2_dump_matrices.py --coins BTC --start 20260427 --end 20260612 \
    --train-end 20260511 --raw-root /path/to/archive
```

On an adequately provisioned machine, `--generate` and the explicitly sized
`--max-input-mib` / `--max-expanded-mib` budgets enable generation. See `--help`.
Then `python scripts/paper2_from_cache.py data/paper2_cache/BTC.npz` evaluates
the static contrast with the shared purged-fold evaluator. The cache's source
hashes must match the checkout. Static-only row alignment is not established
as identical to the historical three-arm run. No production cache is shipped;
only synthetic raw-to-cache and direct-versus-cached tests have been executed.

The permutation-test library retains `correction="legacy"` by default for
historical reproduction. New analyses can explicitly use `correction="plus_one"`
for `(exceedances + 1) / (permutations + 1)`. Historical zero Monte Carlo
p-values must not be interpreted as exact zero probabilities.

### Window and calibration guards

Paper 1 `--cache-only` is explicitly limited to the shipped June 1–6, 2026
window. Raw-data mode recomputes each day under the requested window's frozen
normalization and never reads or overwrites the historical day cache. This is
slower than reusing unversioned caches, but prevents results from depending on
prior runs. Every requested raw day must exist and have usable rows/labels.
Multifold reruns require a fresh output directory instead of silently accepting
an existing, potentially incomplete CSV.

Paper 2 cache generation and validation reject calibration that reaches the
first held-out fold, including the endpoint of every selected forward return.
The calibration boundary is checked against the actual evaluation start and
configured training-window length. Invalid custom windows now fail explicitly;
no historical paper, cache or result has been rewritten.
