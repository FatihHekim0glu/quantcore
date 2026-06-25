"""Sharpe ratio tests: per-observation AND annualized forms, NaN convention."""

from __future__ import annotations

import math

import numpy as np
import pytest

import quantcore as qc
from quantcore import ValidationError


@pytest.mark.unit
def test_annualization_factor() -> None:
    """The annualized Sharpe is the per-observation Sharpe times sqrt(ppy)."""
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.02, 500)
    per_obs = qc.sharpe_ratio(r, periods_per_year=1)
    annual = qc.sharpe_ratio(r, periods_per_year=252)
    assert annual == pytest.approx(per_obs * math.sqrt(252), rel=1e-12)


@pytest.mark.unit
def test_per_observation_matches_mean_over_std() -> None:
    """Per-observation Sharpe = mean / sample-std (ddof=1)."""
    r = np.array([0.01, -0.005, 0.02, 0.0, 0.012])
    expected = float(np.mean(r)) / float(np.std(r, ddof=1))
    assert qc.sharpe_ratio(r, periods_per_year=1) == pytest.approx(expected, abs=1e-15)


@pytest.mark.unit
def test_flat_series_is_nan() -> None:
    """A numerically-flat series has an undefined Sharpe -> NaN (not a fake 0)."""
    assert math.isnan(qc.sharpe_ratio([0.01, 0.01, 0.01, 0.01]))


@pytest.mark.unit
def test_single_observation_is_nan() -> None:
    """A single observation has no dispersion estimate -> NaN."""
    assert math.isnan(qc.sharpe_ratio([0.01]))


@pytest.mark.unit
def test_risk_free_subtracted() -> None:
    """The risk-free rate is subtracted per period before the ratio."""
    r = np.array([0.02, 0.01, 0.03, 0.015, 0.025])
    excess = r - 0.005
    expected = float(np.mean(excess)) / float(np.std(excess, ddof=1)) * math.sqrt(252)
    assert qc.sharpe_ratio(r, risk_free=0.005) == pytest.approx(expected, abs=1e-12)


@pytest.mark.unit
def test_rejects_nonfinite_and_bad_ppy() -> None:
    with pytest.raises(ValidationError, match="non-finite"):
        qc.sharpe_ratio([0.01, np.nan, 0.02])
    with pytest.raises(ValidationError, match="periods_per_year must be >= 1"):
        qc.sharpe_ratio([0.01, 0.02], periods_per_year=0)
