"""End-to-end SIZE and POWER of the honest-edge pipeline.

POWER: a planted-edge series (a genuine positive drift, low costs, low
multiplicity) must clear the full DM + DSR + PBO verdict gate.

SIZE: pure-noise series must FAIL the gate (the honest-NULL outcome) — DM
insignificant and DSR below the 0.95 confidence level under honest multiplicity.

This wires every primitive together exactly as a consumer repo would: Sharpe →
PSR/DSR (with a real V and honest n_trials) + DM (HAC) + PBO → edge_verdict.
"""

from __future__ import annotations

import numpy as np
import pytest

import quantcore as qc


def _run_pipeline(
    strategy: np.ndarray,
    baseline: np.ndarray,
    trial_streams: np.ndarray,
    *,
    n_splits: int = 10,
) -> qc.VerdictResult:
    """Run the full honest-edge pipeline on a strategy vs baseline + a trial grid."""
    # Per-observation Sharpe drives PSR/DSR.
    sr_per_obs = qc.sharpe_ratio(strategy - baseline, periods_per_year=1)
    n_obs = strategy.size
    # Real cross-trial variance from the grid of trial Sharpes (NOT a hardcoded V).
    trial_sharpes = [qc.sharpe_ratio(trial_streams[:, j], periods_per_year=1) for j in range(trial_streams.shape[1])]
    V = qc.variance_of_trial_sharpes(trial_sharpes)
    n_trials = qc.effective_n_trials(trial_streams.shape[1])
    dsr = qc.deflated_sharpe_ratio(
        sr_per_obs, n_obs=n_obs, n_trials=n_trials, variance_of_trial_sharpes=V
    )
    # DM on the performance differential (higher is better).
    dm_stat, dm_p = qc.diebold_mariano(strategy, baseline)
    dm_sig = qc.dm_favours_a(dm_stat, dm_p, greater_is_better=True)
    # PBO over the grid of per-bar trial performance streams.
    pbo = qc.probability_of_backtest_overfitting(trial_streams, n_splits=n_splits).pbo
    return qc.edge_verdict(
        dm_significant=dm_sig,
        deflated_sharpe=dsr,
        n_effective_trials=n_trials,
        pbo=pbo,
    )


@pytest.mark.regression
def test_power_planted_edge_passes() -> None:
    """A strong, persistent planted edge clears the full verdict gate."""
    rng = np.random.default_rng(100)
    n = 2000
    baseline = rng.normal(0.0, 0.01, n)
    # A genuine, large, persistent per-bar edge over the baseline (low vol).
    strategy = baseline + 0.004 + rng.normal(0.0, 0.002, n)
    # A trial grid where the selected stream genuinely dominates (one real edge,
    # the rest noise) -> low PBO, real but small cross-trial V.
    trials = rng.normal(0.0, 0.01, (n, 4))
    trials[:, 0] = 0.004 + rng.normal(0.0, 0.002, n)
    res = _run_pipeline(strategy, baseline, trials)
    assert res.edge is True
    assert res.verdict == qc.Verdict.EDGE
    assert res.deflated_sharpe >= 0.95
    assert res.dm_significant is True
    assert res.pbo is not None and res.pbo < 0.5


@pytest.mark.regression
def test_size_pure_noise_fails() -> None:
    """Pure noise vs noise (no edge) is the honest-NULL: the gate returns NO_ROBUST_EDGE."""
    rng = np.random.default_rng(200)
    n = 2000
    baseline = rng.normal(0.0, 0.01, n)
    strategy = rng.normal(0.0, 0.01, n)  # no edge over the baseline
    trials = rng.normal(0.0, 0.01, (n, 8))  # all noise -> high PBO, no real V edge
    res = _run_pipeline(strategy, baseline, trials)
    assert res.edge is False
    assert res.verdict == qc.Verdict.NO_ROBUST_EDGE


@pytest.mark.regression
def test_size_marginal_edge_fails_under_honest_multiplicity() -> None:
    """A tiny edge that looks real un-deflated FAILS once multiplicity is honest.

    A small per-bar edge can produce a DM-significant differential and a high PSR,
    but under an honest n_trials and a real cross-trial V the DSR should fall below
    the 0.95 confidence level — the multiplicity deflation has teeth.
    """
    rng = np.random.default_rng(300)
    n = 400
    baseline = rng.normal(0.0, 0.01, n)
    strategy = baseline + 0.0006 + rng.normal(0.0, 0.01, n)  # tiny edge, high vol
    # Many trials with real dispersion -> a stiff multiplicity benchmark.
    trials = rng.normal(0.0005, 0.01, (n, 50))
    sr = qc.sharpe_ratio(strategy - baseline, periods_per_year=1)
    trial_sharpes = [qc.sharpe_ratio(trials[:, j], periods_per_year=1) for j in range(50)]
    V = qc.variance_of_trial_sharpes(trial_sharpes)
    dsr = qc.deflated_sharpe_ratio(
        sr, n_obs=n, n_trials=qc.effective_n_trials(50), variance_of_trial_sharpes=V
    )
    # Under honest multiplicity the deflated Sharpe does not clear the 0.95 bar.
    assert dsr < 0.95
    res = qc.edge_verdict(dm_significant=True, deflated_sharpe=dsr, n_effective_trials=50, pbo=0.2)
    assert res.edge is False
