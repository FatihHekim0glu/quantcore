"""Tests for the DSR honest-input helpers: V and effective_n_trials.

These helpers are the fix for the load-bearing DRIFT_REPORT §3b bugs (V hardcoded
to 0.0 / 1.0 / 1/n; n_trials collapsed to 1).
"""

from __future__ import annotations

import numpy as np
import pytest

import quantcore as qc
from quantcore import ValidationError


@pytest.mark.unit
def test_variance_of_trial_sharpes_is_real_sample_variance() -> None:
    """The V helper returns the ddof=1 sample variance of the trial Sharpes."""
    trials = [0.10, 0.05, 0.20, -0.02, 0.13]
    assert qc.variance_of_trial_sharpes(trials) == pytest.approx(
        float(np.var(np.asarray(trials), ddof=1)), abs=1e-15
    )


@pytest.mark.unit
def test_variance_of_trial_sharpes_degenerate_returns_zero() -> None:
    """Fewer than two finite trial Sharpes -> 0.0 (kernel then falls back to PSR)."""
    assert qc.variance_of_trial_sharpes([0.1]) == 0.0
    assert qc.variance_of_trial_sharpes([np.nan, np.inf]) == 0.0


@pytest.mark.unit
def test_variance_of_trial_sharpes_drops_nonfinite() -> None:
    """NaN/inf entries are dropped before the variance (not propagated)."""
    finite = [0.1, 0.2, 0.3]
    assert qc.variance_of_trial_sharpes([*finite, np.nan, np.inf]) == pytest.approx(
        float(np.var(np.asarray(finite), ddof=1)), abs=1e-15
    )


@pytest.mark.unit
def test_expected_sharpe_variance_analytic_formula() -> None:
    """The single-series proxy equals (1 + 0.5 SR^2) / n."""
    assert qc.expected_sharpe_variance(0.2, 500) == pytest.approx(
        (1.0 + 0.5 * 0.2**2) / 500.0, abs=1e-15
    )


@pytest.mark.unit
def test_expected_sharpe_variance_rejects_zero_n() -> None:
    with pytest.raises(ValidationError, match="n_obs >= 1"):
        qc.expected_sharpe_variance(0.1, 0)


@pytest.mark.unit
def test_effective_n_trials_is_product_of_axes() -> None:
    """The honest multiplicity count is the product of every swept-axis size."""
    assert qc.effective_n_trials(3, 3, 5) == 45
    assert qc.effective_n_trials(7) == 7
    assert qc.effective_n_trials(2, 4, 2, 3) == 48


@pytest.mark.unit
def test_effective_n_trials_rejects_empty_and_sub1_axes() -> None:
    """No axes, or any axis < 1, is rejected (no silent collapse to 1)."""
    with pytest.raises(ValidationError, match="at least one grid axis"):
        qc.effective_n_trials()
    with pytest.raises(ValidationError, match="axis size >= 1"):
        qc.effective_n_trials(3, 0, 5)


@pytest.mark.regression
def test_helper_v_feeds_real_deflation_not_collapse() -> None:
    """A real V from the helper must actually deflate (DSR < PSR), unlike V=0.

    This is the regression that would have caught the stock-clusters V=0.0 bug:
    with a genuine cross-trial variance and many trials the DSR must be strictly
    below the un-deflated PSR.
    """
    trials = [0.05, 0.08, 0.11, 0.02, 0.09, 0.14, 0.06]
    real_v = qc.variance_of_trial_sharpes(trials)
    assert real_v > 0.0
    n_trials = qc.effective_n_trials(7)
    dsr = qc.deflated_sharpe_ratio(
        0.11, n_obs=500, n_trials=n_trials, variance_of_trial_sharpes=real_v
    )
    psr = qc.probabilistic_sharpe_ratio(0.11, n_obs=500)
    # The deflation has teeth: the DSR is strictly below the un-deflated PSR.
    assert dsr < psr
    # And the buggy V=0 path would have left DSR == PSR (no deflation at all).
    bug = qc.deflated_sharpe_ratio(
        0.11, n_obs=500, n_trials=n_trials, variance_of_trial_sharpes=0.0
    )
    assert bug == pytest.approx(psr, abs=1e-12)
