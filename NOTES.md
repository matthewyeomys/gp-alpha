# Project notes: current state

Last updated: 7 Dec 2026.

## Done
- Pipeline, operators (basic and extended sets), tests, README.
- Findings 1 to 8 in README (reversal rediscovered; untradeable after costs; intraday vs overnight; richer vocabulary did not help).
- 2026 holdout added (config `splits.holdout`), universe frozen in universe.csv.
- `neutralize` (rank-based) and `src/combine.py` (Fama-MacBeth).
- Orthogonal GP (scripts/07_orthogonal_gp.py, results in results/orthogonal/).

## Latest results (validation 2018 to 2020)
- Hand screen, orthogonal IC beyond (high + low) / close: -overnight +0.0101 (also positive on train); size effect vanished on validation (train +0.0075, val -0.0005).
- Fama-MacBeth on train (z-score version): range reversal t = 5.2, intraday t = 3.0 (continuation), overnight reversal t = -1.0. Combination val IC 0.0339 vs 0.0366 for range reversal alone; gross Sharpe at delay 1 better (0.82 vs 0.58); break-even about 4.5 bps either way.
- Orthogonal GP (rank-based neutralize): train orthogonal IC 0.014 to 0.022, validation 0.002 to 0.008, all below the hand-picked -overnight (0.0101). Interpretation: beyond reversal the GP mostly fits noise.
- First orthogonal run (Pearson neutralize) was invalid: GP exploited heavy-tailed transforms (e.g. intraday cubed); fixed and tested.

## Next steps
1. Fix the sparse-signal loophole: require valid IC on a fraction of days (e.g. 80%) instead of `min_days=250`; add a test.
2. Optionally redo Fama-MacBeth with ranks instead of z-scores (decided in advance: overnight gaps have outliers).
3. Freeze ONE final model using train and validation only (candidates: (high + low) / close, or a rank-based combination with -overnight).
4. Run the 2026 holdout once, with costs; record the result whatever it is.
5. Update README findings (orthogonal alphas, both loopholes) and resume bullets.
