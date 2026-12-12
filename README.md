# Can the shape of an order book help predict price moves?

Aleksei Karpov · Two working papers on Hyperliquid

Suppose ten bitcoin are up for sale. Nine might be available at the lowest asking price, or just one. You can’t tell from the total.

An *order book* shows how much people want to buy or sell at each price. I wanted to know whether the way those orders cluster around certain prices could help predict the next move. Would it tell me anything I couldn’t already learn from measures like the gap between the highest bid and the lowest asking price?

I tested the idea twice using data from Hyperliquid, a cryptocurrency exchange. **Neither study found a statistically significant improvement in its main test.**

## What happened to the simulated orders?

Every 30 seconds, I simulated placing a buy order and a sell order. For a buy order to count as a success, it had to go through and the next price change had to be up. For a sell order, the price had to fall. I counted orders that never went through as misses.

The first model used about 70 market measurements. To build the second, I plotted the 20 best prices on each side of the book as 40 points and made a separate plot of the last 200 trades. A mathematical method called *persistent homology* let me describe the clusters and loops in those plots with seven more numbers.

Look at the Bitcoin graph in the top left. At the same rate of false alarms, did the model with those extra numbers (red) catch more successes than the original (blue)? In places it’s hard to see that there are two curves.

[![Five graphs comparing predictions with and without shape measurements. The red and blue curves nearly overlap for Bitcoin, Ethereum and Solana.](paper/figures/fig_roc.png)](paper/figures/fig_roc.pdf)

The red model scored slightly higher on Bitcoin and slightly lower on Ethereum. When I repeated the comparison over seven separate periods, none of the five contracts showed a statistically significant average improvement.

<details>
<summary><strong>How I measured shape</strong></summary>

For each of the 20 highest bids and 20 lowest asking prices, I plotted how far the price sat from the midpoint, how much people wanted to trade at that price and the total value of orders on that side up to that level. In the [trade plot](paper/figures/fig_flow_cloud.pdf), a point’s position depended on the size and direction of the trade, how recently it happened and its price relative to the midpoint.

Imagine joining points that lie within a certain distance of one another. Two groups can look quite separate until you allow a slightly longer line. Then one connection is enough to join them.

Persistent homology records the distances at which groups merge and loops appear or fill in. Loops were rare in my data. Of the seven measurements that went into the model, six described clusters and just one described loops.

The public data gave me the quantity waiting at each price. I had to estimate where my simulated order would sit in the queue. That assumption affects which orders go through, so it matters when interpreting the results.

</details>

## Does it help to follow the changes?

For the second paper, I tried to predict the start of an unusually large price swing in either direction. I measured each swing over 30 seconds.

I took a short stretch of trading and summarized the imbalance between buy and sell orders in a single snapshot. Then I broke the same stretch into shorter intervals and tracked which clusters and loops lasted from one interval to the next. Knowing that history gave the model no clear advantage on Bitcoin, Ethereum or Solana.

What did the snapshot itself contribute? Adding it to a model with nine market measurements improved predictions for all three cryptocurrencies. Only the Bitcoin result held up after I adjusted for testing three markets.

Then I gave the model a more detailed account of recent price swings, measured over one, five and 30 minutes. The advantage of adding the snapshot shrank by about half. Even the Bitcoin result fell short of the statistical cutoff this time.

I’d be cautious about giving the geometry too much credit here. Recent prices alone told me some of what I’d picked up from the shape of the orders. And roughly 78% of the large moves in the test data came during one turbulent stretch across all three markets.

[Paper 1 on SSRN · Simulated orders](https://doi.org/10.2139/ssrn.6938398) · [Paper 2 on SSRN · Large price moves](https://doi.org/10.2139/ssrn.7002981)

<details>
<summary><strong>Exact results and how I scored the predictions</strong></summary>

Each entry shows how much the score changed when I added the measurements in the first column. A positive number means the model did better.

| Comparison | Bitcoin | Ethereum | Solana |
| --- | ---: | ---: | ---: |
| Paper 1 · Add shape to the market model (ROC-AUC) | +0.0016 | −0.0038 | +0.0008 |
| Paper 2 · Track changes as well as taking a snapshot (PR-AUC) | −0.0008 | +0.0031 | +0.0032 |
| Paper 2 · Add a snapshot to the nine-measure model (PR-AUC, secondary test) | +0.0182 | +0.0202 | +0.0088 |

**Paper 1.** I used the midpoint between the highest bid and the lowest asking price. The first change in that midpoint after an order went through determined whether the move was favourable. ROC-AUC measures how often the model ranks a randomly chosen success above a randomly chosen miss. The first row covers the original test period. The seven-period comparison was a follow-up.

**Paper 2.** I defined a large move using the cutoff for the largest 1% of 30-second price changes in the training data, counting rises and falls alike. After each prediction I left a 30-second gap, then checked whether a new burst began in the following 30 seconds.

I used the area under the precision–recall curve (PR-AUC) to weigh two questions. What fraction of the alerts were right? What fraction of actual events did the model catch? The two Paper 2 rows give the average change in score across six test periods. All three p-values for the main comparison exceeded 0.07.

**A correction to Paper 2.** In the secondary test, shifting the snapshot measurements far enough in time brought the gain within ±0.003. Shuffling them left a gain of +0.0069 for Ethereum. I overstated how much the shuffle removed in the discussion. The [errata](ERRATA.md) cover this and the corrections to Paper 1.

</details>

## Checking the research

The [table and figure index](docs/README.md#where-each-result-comes-from) lists the scripts and saved results behind the papers. You can run five analyses with the features and logs in this repository. A full rerun requires the original Hyperliquid archive, which I haven’t included. I’m also missing some of the original logs for Paper 2, including those for Tables 4 and 5. [Data coverage](data/README.md)

<details>
<summary><strong>Registration dates and prior access to the data</strong></summary>

The two studies share six days of data, June 1–6, 2026. In the [plan for Paper 2](docs/paper2_zigzag_ofi_plan.md), I described June 1 as a training day. I’d already looked at Bitcoin data for that day in an exploratory check. Under the schedule I used, June 1 fell in a test period.

Each study has a timestamped file containing a digital fingerprint of its research plan. The Bitcoin timestamps establish that those files existed by the time of the corresponding blocks. They can’t establish when I first saw the data. Both registration records describe an embargo. The repository includes the plan for Paper 2 and the hashes of the three protocol documents for Paper 1.

[Paper 1 registration](https://doi.org/10.17605/OSF.IO/WY2Q9) · [Paper 2 registration](https://doi.org/10.17605/OSF.IO/6GBKD) · [Data and registration history](docs/PROVENANCE.md) · [How to verify the timestamps](docs/README.md#how-to-check-them)

</details>

<details>
<summary><strong>Run the analyses with Python 3.12 or later</strong></summary>

Run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows PowerShell, use .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,collector]"
python scripts/verify_artifacts.py
python scripts/reproduce.py --suite quick
```

Some older scripts overwrite their previous results. The runner works in a temporary copy and saves its output in `results/reproduction/`.

Use `--suite full` to run all 13 scripts that work with the included files. The runner compares four CSV files and six figures with a reference run that used a fixed random seed. Its report lists any figure checks it skipped because the Matplotlib versions differed.

These commands rerun the main Bitcoin analysis using the June 1–6 cache and check how the choice of replacement values for missing data affected the results.

```bash
python scripts/rq1_hl.py --coin BTC --cache-only --seed 0 --output results/rq1_btc.csv
python scripts/rq1_imputation_audit.py
```

In the original analysis I calculated separate medians for the training and test sets. Add `--imputation train` to the first command to use the training medians for both sets. [Results by market](docs/VALIDATION.md#imputation-sensitivity)

For raw-data runs, point `AEGIS_ROOT` to the exact archive, including both parts of the May 4 recording. The static feature exporter supports only the snapshot analysis. To track changes over time in Paper 2, install `.[zigzag]` on Linux or WSL for the `dionysus` dependency. [Raw-data commands](docs/README.md#where-each-result-comes-from)

The [validation record](docs/VALIDATION.md) lists the checks I ran locally on Windows and Linux. At the time of that review, I hadn’t run the workflow on GitHub Actions.

</details>

The code uses the [MIT license](LICENSE). Separate terms apply to the papers and their figures. [License details](LICENSES.md) · [How to cite the papers](CITATION.cff)
