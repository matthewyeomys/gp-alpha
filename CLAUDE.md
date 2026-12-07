# GP Alpha

Genetic programming search for stock-selection signals on 89 S&P 100 stocks (2010 to Nov 2026), with cost-aware backtests. Findings so far are in README.md; the current state and open tasks are in NOTES.md.

## Commands
- Install: `uv venv && uv pip install -r requirements.txt` (Python 3.13; 3.16 lacks wheels for pyarrow)
- Tests: `uv run pytest` (pytest.ini sets pythonpath and testpaths)
- Build data: `uv run python scripts/01_get_data.py` (cached by date range in data/raw/)
- Experiments: `scripts/02` to `scripts/07`; long sweeps run in parallel, prefix with `caffeinate -i` on macOS
- Quick check of a sweep script: `uv run python scripts/07_orthogonal_gp.py --smoke`

## Layout
- `src/data.py` download, clean, returns and features; `src/operators.py` GP building blocks; `src/fitness.py` daily rank IC, fitness, neutralize; `src/evolve.py` DEAP setup and `run_tracked`; `src/backtest.py` long-short backtest with costs; `src/combine.py` Fama-MacBeth weights
- `config.yaml` holds splits and settings; `universe.csv` freezes the 89 tickers
- Panels are dicts of DataFrames, dates x tickers, all with identical index and columns

## Research rules (do not break)
- Splits: train 2010 to 2017, validation 2018 to 2020, test 2021 to 2025 (ALREADY USED, never select on it), holdout Jan to Nov 2026 (run ONCE on a frozen final model).
- Drop the last row of each split before scoring (its forward return leaks into the next period).
- `fwd_returns*` panels are answer keys: never GP inputs.
- Every operator must pass `test_no_lookahead` in tests/test_operators.py.
- `build_pset(kind)` and `inputs_for(kind)` must agree; panels are passed to compiled formulas by position.
- Keep old experiments reproducible: new behaviour goes behind a config switch or new argument with the old default.
- Record how many variants were tried; prefer fewer, pre-decided experiments over fishing on validation.

## Gotchas
- `evaluate` catches all exceptions and returns BAD_SCORE (-1). A mismatch between inputs and pset fails silently, so check `pset.arguments`.
- GP exploits gaps between fitness and intent. Known cases: Pearson-based neutralize (fixed: neutralize now works in rank space); sparse signals active on few days pass the fixed `min_days=250` (not yet fixed).
- DEAP `creator` classes are created once per process (guarded by hasattr).

## How Matthew likes to work
- Explain intuition before formalism; give hints before full solutions and review his attempts.
- No em dashes in prose or documents; use commas, colons or semicolons.
