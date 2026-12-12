# Errata

Corrections to the versions of the two papers posted on SSRN (v2), found while
preparing this repository. The LaTeX sources in `paper/` and `paper2/` are kept
exactly as posted. The Paper 2 correction qualifies the interpretation of a
secondary placebo result; it does not change the reported primary contrast.
Chronology and reproduction limitations are documented separately in
[docs/PROVENANCE.md](docs/PROVENANCE.md).

## Paper 1 ([SSRN 6938398](https://doi.org/10.2139/ssrn.6938398))

1. **Table 3 (sensitivity to the regularization strength C), row C = 0.01,
   BTC and SOL p-values.** At this C the strong L1 penalty leaves the two
   models almost identical (ΔAUC of order 10⁻⁶), so the DeLong p-value is a
   ratio of two near-zero quantities. The logistic regression uses
   scikit-learn's liblinear solver without a fixed seed, and that run-to-run
   noise dominates these two p-values: the table prints 0.92 (BTC) and 0.78
   (SOL), the saved run in `docs/rq1_c_sensitivity.csv` has 0.53 and 0.37,
   and two reruns gave 0.39 and 0.76 (BTC) and 0.55 and 0.91 (SOL). These two
   cells should be read as ΔAUC = 0.000 with no informative p-value, and the
   p-value bounds in the paragraph after the table as applying to C ≥ 0.03.
   No value of C gives a significant ΔAUC, so the conclusion is unchanged.

2. **Table 6 (per-feature BH-FDR), ETH column.** Four of the seven PD features
   pass Benjamini–Hochberg at q = 0.05 on ETH, as the run log records
   (`docs/rq1_hl_eth.log`, "BH-FDR q=0.05: 4/7"). Besides the two starred
   features, `book_h0_max` (permutation p = 0.028) and `book_h0_entropy`
   (p = 0.023) should also be starred. Neither is significant on BTC or SOL,
   so `flow_h0_total` is still the only feature that passes on all three
   primary symbols. For the same reason, the sentence in the appendix on linear
   redundancy saying the other PD features "do not survive the BH-FDR test"
   should read "do not survive the BH-FDR test on all three primary symbols".

3. **Protocol deviations, D6.** The statement that the pipeline scoring the
   multi-fold extension "is byte-identical to the anchored one" is too strong.
   The multi-fold runs use the same scoring logic as the registered run, but
   the scripts gained two options after that run (a variable for the raw-data
   location and an optional gradient-boosting robustness row). The default,
   registered path is unchanged.

4. **Missing-value preprocessing.** The historical Paper 1 analysis computes
   medians independently within the training and test frames, rather than
   fitting all preprocessing on training data alone. It adds no missingness
   indicators. This uses test-feature distribution information and is disclosed
   as a preprocessing limitation. The current code preserves that behavior
   explicitly for reproduction and offers a train-fitted alternative. A seeded
   five-coin sensitivity check on the included cache found no significant
   positive incremental AUC under either policy; the numeric changes and scope
   are recorded in [docs/VALIDATION.md](docs/VALIDATION.md#imputation-sensitivity).

## Paper 2 ([SSRN 7002981](https://doi.org/10.2139/ssrn.7002981))

1. **Discussion: feature-permutation and time-shift placebos.** The claim that
   both controls collapse the static-over-baseline lift to within ±0.003 is too
   broad. Table 1 rounds the ETH feature-permutation lift to +0.007;
   `docs/paper2_eval_eth_full.log` records +0.0069, compared with an unshuffled
   lift of +0.0202. The corresponding BTC and SOL shuffle lifts are +0.0005 and
   +0.0008. The ±0.003 bound applies to the reported large time-shift placebos,
   not to every feature-permutation control. Read the earlier statement that
   the shuffle control "collapses it in every case" as a reduction, not a
   disappearance of the ETH lift. The primary dynamic-over-static estimates
   and their reported p-values are unaffected by this wording correction.
