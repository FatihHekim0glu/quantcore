# quantcore

[![ci](https://github.com/FatihHekim0glu/quantcore/actions/workflows/ci.yml/badge.svg)](https://github.com/FatihHekim0glu/quantcore/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![tests](https://img.shields.io/badge/tests-76%20passing-brightgreen)
![torch-free](https://img.shields.io/badge/deps-numpy%20·%20scipy%20·%20statsmodels-informational)
![license](https://img.shields.io/badge/license-MIT-green)

**The single source of truth for honest backtest statistics across a 19-project
ML + Finance portfolio.** A small, torch-free kernel of the multiple-testing and
no-leakage primitives that decide whether a strategy has a *real* edge — Deflated
Sharpe, PBO, Diebold-Mariano, HAC, purged walk-forward — implemented once,
oracle-tested, and depended on by every tool instead of being copy-pasted.

## Why this exists

A portfolio audit found the **same honest-stats code reimplemented in ~14 repos**,
and the copies had quietly drifted. The kernels were fine; the *callers* weren't.
The Deflated Sharpe Ratio — the headline overfitting guard — was being fed a
**fabricated cross-trial variance** in three different ways:

| Repo | What it passed for `variance_of_trial_sharpes` | Effect |
| --- | --- | --- |
| stock-clusters | `0.0` | `sqrt(V)=0` → benchmark 0 → **DSR silently collapses to PSR (no deflation at all)** |
| volforecast | `1.0` | arbitrary, non-data-driven deflation → DSR pinned near 0 |
| mvts-forecast | `1/n` | shrinks with sample size — the *opposite* of cross-trial dispersion |

Each repo's tests were green. None of these *crashed* — they were rigor theater: a
multiple-testing correction that wasn't correcting. `quantcore` fixes the bug class
at the source by shipping a kernel that **demands a real `V`** plus a
`variance_of_trial_sharpes(...)` helper that computes the genuine cross-trial
variance — so a magic constant can't be passed anymore. See
[`DRIFT_REPORT.md`](DRIFT_REPORT.md) for the full per-primitive survey (9 repos)
and every bug fixed.

## Install

Not on PyPI (the name is taken by an unrelated project). Pin the git tag:

```toml
# pyproject.toml
dependencies = ["quantcore @ git+https://github.com/FatihHekim0glu/quantcore@v0.1.0"]
```

```bash
pip install "quantcore @ git+https://github.com/FatihHekim0glu/quantcore@v0.1.0"
```

## Quickstart

```python
import numpy as np
from quantcore import (
    sharpe_ratio, deflated_sharpe_ratio, variance_of_trial_sharpes,
    effective_n_trials, edge_verdict,
)

returns = np.random.default_rng(0).normal(0.0004, 0.01, 1000)  # per-period returns

ann_sr = sharpe_ratio(returns, periods_per_year=252)   # annualized (reporting)
obs_sr = sharpe_ratio(returns, periods_per_year=1)     # per-observation (what PSR/DSR consume)

# You searched N strategies and kept the best. Deflate its Sharpe for selection bias:
trial_sharpes = [obs_sr, 0.01, 0.008, -0.002]          # per-observation Sharpe of each trial
dsr = deflated_sharpe_ratio(
    obs_sr,
    n_obs=len(returns),
    n_trials=len(trial_sharpes),
    variance_of_trial_sharpes=variance_of_trial_sharpes(trial_sharpes),  # REAL cross-trial V
)

# The canonical edge gate: DM-significant AND DSR >= 1 - alpha AND (PBO < 0.5 if a grid was searched)
verdict = edge_verdict(
    dm_significant=True,
    deflated_sharpe=dsr,
    n_effective_trials=effective_n_trials(3, 3, 4),  # honest: product of every swept axis = 36
)
print(verdict.verdict)  # Verdict.EDGE or Verdict.NO_ROBUST_EDGE
```

## API

| Area | Functions |
| --- | --- |
| **Sharpe** | `sharpe_ratio(returns, *, risk_free=0.0, periods_per_year=252)` — `periods_per_year=1` for per-observation |
| **Probabilistic / Deflated Sharpe** (Bailey & López de Prado) | `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `variance_of_trial_sharpes` (real cross-trial `V`), `expected_sharpe_variance` (single-series proxy), `effective_n_trials(*axes)` |
| **HAC / Newey-West** | `newey_west_lrv` (long-run variance ω̂), `newey_west_se` (`sqrt(ω̂/T)`), `andrews_lag` (Andrews 1991) |
| **Diebold-Mariano** | `diebold_mariano(a, b, *, reference="normal"\|"t", hln_correction=False)`, `dm_favours_a` |
| **Jobson-Korkie-Memmel** | `jobson_korkie_memmel` (Memmel 2003 Sharpe-difference p-value) |
| **PBO / CSCV** | `probability_of_backtest_overfitting`, `PBOResult` (Bailey et al. 2017) |
| **Walk-forward** | `purged_walk_forward_folds`, `WalkForwardFold` (purge + embargo, leakage-free) |
| **Verdict** | `edge_verdict`, `Verdict`, `VerdictResult` |

## Correctness

- **Torch-free.** `numpy`, `scipy`, `statsmodels` only — no torch / sklearn / onnx.
- **Oracle-parity tested.** PSR/DSR match an independent `scipy.stats` closed-form
  reference to machine precision, and the kernel matches the portfolio's previously
  validated implementations to `0.00e+00` over thousands of random inputs.
- **Size *and* power.** A planted-edge series passes the full DM + DSR + PBO verdict;
  pure noise fails it — so the honest null is demonstrated, not assumed.
- **76 tests**, `ruff` + strict `mypy` clean, enforced in CI.

## Design notes

- **The DSR demands a real `V`.** There is no default for `variance_of_trial_sharpes`
  on the kernel — you must pass the genuine cross-trial variance (or the documented
  single-series proxy). This is deliberate: it makes the original bug impossible.
- **Per-observation vs annualized Sharpe is explicit.** PSR/DSR/Memmel consume the
  *per-observation* Sharpe; reporting uses the *annualized* one. Mixing them is a
  silent `sqrt(252)` footgun, so `periods_per_year` is always explicit.
- **Diebold-Mariano convention is not hidden.** The default is the Normal reference
  with a HAC denominator; Student-t + Harvey-Leybourne-Newbold small-sample
  correction is opt-in (`reference="t", hln_correction=True`). The sign is
  caller-controlled (`dm_favours_a(..., greater_is_better=)`) — never baked in.
- **The verdict gate is one rule, stated once.** `edge = DM-significant AND
  DSR ≥ 1−α (default 0.95) AND (PBO < 0.5 when a grid was searched)`.

## Used by

The honest-stats engine behind the quant tools at
[fatihhekimoglu.com](https://fatihhekimoglu.com) — regime-hmm, volforecast,
mvts-forecast, stock-clusters, algo-system, rl-trader, rl-allocator,
hrp-portfolio, and more — replacing their per-repo copies with one versioned
dependency.

## License

MIT — see [LICENSE](LICENSE).
