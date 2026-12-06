# GP Alpha: evolving stock-selection signals with genetic programming

Can genetic programming discover predictive trading signals from raw price data, and do they survive out-of-sample testing and realistic trading costs?

This project evolves formula-based signals for 89 S&P 100 stocks (2010 to November 2026), scores them by their rank correlation with next-day returns, and tests the best ones on held-out data with a cost-aware long-short backtest.

## Key findings

1. **Evolution rediscovered intraday reversal.** Across seeds and settings, the GP converged on `(high + low) / close`: where a stock closed relative to the midpoint of its daily range. Stocks sold off into the close tend to bounce the next day.
2. **It beat a simple reversal benchmark out of sample.** Validation IC (2018 to 2020) of 0.037 vs 0.026 for `-returns`, consistent across random seeds.
3. **A complexity penalty kept formulas simple at little cost.** A penalty of 0.0002 per node retained 94% of the validation IC while cutting formula size by 73%. Stronger penalties caused the search to collapse on some seeds.
4. **The signal decayed on the test set and was untradeable.** On 2021 to 2025, IC fell to 0.004 (the benchmark fell similarly, suggesting a regime change). Daily turnover of about 155% gave a break-even cost of about 2 bps, far below a realistic 10 bps.
5. **Cost-aware fixes did not rescue it.** Penalising turnover in the fitness function removed the predictive power; targeting 5-day returns produced clear overfitting (train IC about 0.03, validation IC about 0); a buffered portfolio cut turnover by only 20%.
6. **Why:** the signal's day-to-day rank autocorrelation is about 0. Its information lasts one day, so it cannot be held long enough to cover trading costs.
7. **The reversal is an intraday effect.** Splitting daily returns into overnight and intraday parts, the intraday part carries almost all of the reversal (train IC 0.015 for `-intraday` vs 0.004 for `-overnight`). This fits temporary selling pressure during trading hours rather than news, which arrives overnight and tends to persist.
8. **A richer vocabulary did not help.** Adding new inputs (overnight and intraday returns, dollar volume) and operators (`ts_rank`, `ts_corr`, `ts_max`, `ts_min`, `zscore`, `abs`, `sign`, `log`) at the same search budget lowered mean validation IC (0.031 vs 0.037), and the evolved formulas still converged on intraday reversal (average daily rank correlation of 0.63 to 0.82 with `-intraday`). A larger search space made the search harder without finding new information.

**Takeaway:** statistical predictiveness (IC) is not profitability. A signal must be judged on out-of-sample data, net of costs, and with realistic execution delay.

![Test period equity curves](results/test_equity.png)

## Method

- **Data:** daily OHLCV for S&P 100 constituents from yfinance, split-adjusted. Tickers with more than 5% missing history were removed, and the resulting 89-stock universe is frozen in `universe.csv`. Derived inputs: daily, overnight and intraday returns, and dollar volume.
- **Splits:** train 2010 to 2017, validation 2018 to 2020, test 2021 to 2025 (looked at once, after the formula was frozen), and a fresh holdout from January to November 2026, reserved for the final check of any new variant.
- **Building blocks (basic set):** arithmetic (`add`, `sub`, `mul`, protected `div`), cross-sectional `rank`, and time-series `delay`, `delta`, `ts_mean`, `ts_std` over 5, 10 and 20 days, applied to open, high, low, close, volume and returns.
- **Extended set** (switch `gp.pset` in `config.yaml`): adds `ts_max`, `ts_min`, `ts_rank`, `ts_corr`, `abs`, `sign`, signed `log` and cross-sectional `zscore`, plus overnight returns, intraday returns and dollar volume as inputs.
- **Fitness:** mean daily Spearman rank correlation (IC) between the signal and next-day returns, minus optional penalties for formula size and turnover.
- **Evolution:** DEAP, population 300, 40 generations, tournament selection, subtree crossover and mutation, depth limit 6.
- **Backtest:** dollar-neutral, long top 20% and short bottom 20% daily, 10 bps cost per unit of turnover, with and without a one-day execution delay.

## Repository structure

```
config.yaml            date splits, GP and backtest settings
universe.csv           the frozen 89-stock universe
src/
  data.py              download, clean, compute returns, save panels
  operators.py         GP building blocks
  fitness.py           daily IC and fitness
  evolve.py            DEAP setup and tracked evolution loop
  backtest.py          long-short backtest with costs and buffering
scripts/
  01_get_data.py       build the data panels
  02_run_gp.py         complexity-penalty sweep (parallel)
  03_evaluate.py       final backtest, including the test set
  04_cost_sweep.py     turnover penalty and 5-day horizon sweep
  05_buffer.py         buffered-portfolio experiment
  06_pset_compare.py   basic vs extended building blocks
tests/                 unit tests, including look-ahead checks
notebooks/             exploration only
results/               CSV outputs and charts
```

## How to run

Requires Python 3.13 and [uv](https://github.com/astral-sh/uv).

```bash
uv venv && uv pip install -r requirements.txt
uv run pytest
uv run python scripts/01_get_data.py
uv run python scripts/02_run_gp.py
uv run python scripts/03_evaluate.py
```

## Limitations and future work

- **Survivorship bias:** the universe is today's S&P 100, chosen with hindsight.
- **Unit-blind operators:** the GP can add prices to returns; a strongly typed GP would prevent this.
- **Simple cost model:** a flat 10 bps per unit of turnover, with no market impact.
- **Future work:** orthogonal alphas (scoring formulas only on what they predict beyond intraday reversal), sector-neutral signals, cross-validated fitness across sub-periods, and alternative data inputs.
