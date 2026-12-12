# Validation and review record

Review date: 2026-12-10. This is a local, uncommitted repository review, not a
published release. The original development repository was not modified.

## Checks performed

- Windows / Python 3.14: 220 tests passed; the zigzag module was skipped because
  Dionysus is unavailable there. Joblib emitted a physical-core-query warning
  and used the logical-core count; no test failed.
- Ubuntu 24.04 / WSL / Python 3.12: 224 tests passed, including zigzag and the
  mocked recorder lifecycle tests. Websockets 16.0 was installed in an isolated
  verification directory, not into the user's Python environment.
- Cache and command checks also passed independently (26 tests), including
  source line-ending portability. Source digests normalize CRLF to LF;
  raw archive and array digests retain exact-byte semantics.
- Ruff lint and formatting checks pass. A wheel was built without dependency
  downloads. The wheel contains the library; use the repository checkout for
  analysis scripts, papers and data.
- All 193 historical artifacts pass the manifest verifier in the working tree,
  staged index and an exported staged checkout. Anchors, timestamp
  proofs, paper sources and binary caches use exact-byte hashes. CSV/log checks
  normalize CRLF to LF for checkout portability.
- The final 13-script seeded regression suite completed with fresh-output checks:
  all four CSVs matched at absolute tolerance 1e-9, and all six PNGs matched
  byte-for-byte in the tested Windows environment. The Linux quick suite also
  passed (five scripts and the redundancy CSV comparison). Reports are saved as
  [Windows](checks/reproduction_windows.json) and [Linux](checks/reproduction_linux.json).
  These are regression checks against a seeded pre-review reference, not a full
  raw-data reproduction of the papers. Each report identifies the exact copied
  source files; later cache portability changes were covered by the final tests.
- The new primary command `rq1_hl.py --coin BTC --cache-only --seed 0` completed
  without opening the raw archive and wrote a separate result under `results/`.
- The new command tests reject absent regenerated outputs and failed multifold
  subprocesses. Incomplete fold files are not promoted to completed outputs.

GitHub Actions configuration uses the official [checkout](https://github.com/actions/checkout)
and [setup-python](https://github.com/actions/setup-python) actions. It has not
run on GitHub: nothing has been pushed. Local checks do not imply that hosted runners have been verified.

## Imputation sensitivity

The historical Paper 1 scripts impute each frame with its own medians. A new
train-fitted mode freezes the medians on training data. The following comparison
uses C=0.1, seed 0, training June 1–4 and testing June 5–6, with the included
cache and the Windows package versions recorded in the accompanying JSON.

| Coin | Historical ΔAUC | Train-fitted ΔAUC | Historical p | Train-fitted p |
|---|---:|---:|---:|---:|
| BTC | +0.001552 | +0.001554 | 0.5088 | 0.5081 |
| ETH | −0.003821 | −0.003827 | 0.1676 | 0.1623 |
| SOL | +0.000763 | +0.000728 | 0.8401 | 0.8472 |
| ORDI | −0.015669 | −0.015605 | 0.0691 | 0.0689 |
| TIA | −0.006887 | −0.007514 | 0.5529 | 0.5211 |

Neither policy yields a significant positive incremental AUC in this check.
This is one seeded sensitivity analysis on one cached window, not a proof of
absence of preprocessing bias and not a rerun of every sensitivity table.
Full-precision results are in [checks/imputation_audit.csv](checks/imputation_audit.csv);
input/source hashes and environment metadata are in
[checks/imputation_audit.json](checks/imputation_audit.json).

Reproduce it with `python scripts/rq1_imputation_audit.py`; new output goes to
`results/`. Historical CSVs and logs have not been replaced by these values.

## Scope and remaining limitations

The new Paper 2 cache format and evaluator passed synthetic raw-to-cache,
integrity and direct-versus-cached tests. No production Paper 2 matrix export
or full historical raw-data rerun was performed. The current schema contains
only the static contrast, with no zigzag or sequence-model arrays. See
[PROVENANCE.md](PROVENANCE.md) for missing historical outputs and prior data exposure.

Full archive generation was deferred when less than 500 MB of disk was free; no partial production export is presented as evidence.
The archived raw feed is not distributed, so independent end-to-end reproduction
still requires obtaining it separately and provisioned compute.

The private research/application plan and local verification working files are
excluded from Git. The frozen Paper 2 plan retains its historical local path
because editing that line would break the registered hash. It is not a portable
configuration value; new scripts use explicit paths or `AEGIS_ROOT`.

No release URL, DOI or release date has been invented in `CITATION.cff`.
Review the current README, errata and this record before the initial commit.

## Fresh-review fixes (2026-12-10)

Three custom-window/input defects were corrected after the quick independent
review. Paper 2 validates calibration's forward-return endpoint against the
first test boundary. Paper 1 raw runs no longer reuse unversioned cached
features and reject missing, empty or unusable days. The historical cache is
restricted to its registered June 1–6 window. Multifold runs refuse existing
results instead of silently treating them as current.

The 36 focused cache/command tests passed. The documented BTC cache-only run
with seed 0 reproduced its prior CSV byte-for-byte, and all 193 historical
artifact hashes still match. No full raw-data rerun was performed for these
guards. The earlier 13-script regression reports remain records of their own
source snapshots; the guard changes are covered by the new tests.


## Split-day completeness follow-up

Both raw-data entry points now require the main May 4, 2026 archive file and
its `.late` companion. A shared file-membership check prevents either component
alone from counting as a complete day. This does not replace content verification
against the raw-file manifest.

Final checks: 220 Windows tests passed (zigzag skipped); all 20 affected loader
and command tests passed on Linux. The preceding full Linux suite remains the
224-test run recorded above. Ruff and edited-file whitespace checks passed.
Tests cover each missing component in both commands, the complete split day,
and ordinary single-file days. Historical artifacts were not modified.
