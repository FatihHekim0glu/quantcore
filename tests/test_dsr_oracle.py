"""PSR / DSR oracle + parity tests.

(a) PUBLISHED-form oracle: PSR and DSR re-derived independently with
    ``scipy.stats.norm`` (the Bailey-López de Prado closed form), matched to 1e-10.
(b) PARITY: byte-exact agreement with the validated ``regime-hmm:evaluation/dsr.py``
    kernel on shared random inputs (to 1e-10).
(c) PROPERTY / sanity: PSR in [0, 1]; DSR monotone non-increasing in n_trials and
    monotone non-decreasing in the observed Sharpe; single-trial / zero-V collapse.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types

import numpy as np
import pytest
from scipy.stats import norm

import quantcore as qc
from quantcore import ValidationError

_EULER = 0.5772156649015329
_TOL = 1e-10


# --------------------------------------------------------------------------- #
# Independent scipy reference (the published Bailey-LdP closed form)           #
# --------------------------------------------------------------------------- #
def _psr_ref(sr: float, *, n_obs: int, skew: float, kurt: float, benchmark: float) -> float:
    var = 1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr * sr
    z = (sr - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(var)
    return float(norm.cdf(z))


def _srstar(V: float, N: int) -> float:
    if N == 1 or V == 0.0:
        return 0.0
    z1 = float(norm.ppf(1.0 - 1.0 / N))
    z2 = float(norm.ppf(1.0 - 1.0 / (N * math.e)))
    return math.sqrt(V) * ((1.0 - _EULER) * z1 + _EULER * z2)


def _dsr_ref(sr: float, *, n_obs: int, n_trials: int, V: float, skew: float, kurt: float) -> float:
    return _psr_ref(sr, n_obs=n_obs, skew=skew, kurt=kurt, benchmark=_srstar(V, n_trials))


# --------------------------------------------------------------------------- #
# (a) PSR / DSR vs the scipy oracle                                           #
# --------------------------------------------------------------------------- #
@pytest.mark.parity
@pytest.mark.parametrize(
    ("sr", "n_obs", "skew", "kurt", "benchmark"),
    [
        (0.05, 250, 0.0, 3.0, 0.0),
        (0.10, 500, -0.5, 5.0, 0.0),
        (0.08, 1000, 0.3, 4.0, 0.02),
        (0.02, 120, 0.0, 3.0, 0.0),
    ],
)
def test_psr_matches_scipy(
    sr: float, n_obs: int, skew: float, kurt: float, benchmark: float
) -> None:
    """PSR matches an independent scipy.stats.norm reference to 1e-10."""
    mine = qc.probabilistic_sharpe_ratio(
        sr, n_obs=n_obs, skew=skew, kurtosis=kurt, benchmark_sharpe=benchmark
    )
    ref = _psr_ref(sr, n_obs=n_obs, skew=skew, kurt=kurt, benchmark=benchmark)
    assert abs(mine - ref) <= _TOL


@pytest.mark.parity
@pytest.mark.parametrize(
    ("sr", "n_obs", "n_trials", "V"),
    [
        (0.10, 500, 1, 0.001),
        (0.10, 500, 10, 0.001),
        (0.08, 1000, 100, 0.0005),
        (0.12, 750, 250, 0.002),
        (0.06, 300, 24, 0.0008),
    ],
)
def test_dsr_matches_scipy(sr: float, n_obs: int, n_trials: int, V: float) -> None:
    """DSR matches an independent scipy.stats.norm reference to 1e-10."""
    mine = qc.deflated_sharpe_ratio(
        sr, n_obs=n_obs, n_trials=n_trials, variance_of_trial_sharpes=V
    )
    ref = _dsr_ref(sr, n_obs=n_obs, n_trials=n_trials, V=V, skew=0.0, kurt=3.0)
    assert abs(mine - ref) <= _TOL


@pytest.mark.parity
def test_psr_known_value_zero_sharpe() -> None:
    """A zero observed Sharpe against a zero benchmark gives exactly PSR = 0.5."""
    assert qc.probabilistic_sharpe_ratio(0.0, n_obs=100) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parity
def test_expected_max_sharpe_extreme_value_asymptotics() -> None:
    """SR*_0 with V=1 reproduces the expected max of N standard normals.

    The published extreme-value approximation for E[max of N iid N(0,1)] is
    ~1.54 (N=10), ~2.51 (N=100), ~3.24 (N=1000); the Gumbel formula
    (1-gamma)z(1-1/N) + gamma z(1-1/(Ne)) used by the DSR benchmark must land on
    these to a few percent (it is an approximation, not the exact order statistic).
    """
    expected = {10: 1.54, 100: 2.51, 1000: 3.24}
    for n, approx in expected.items():
        srstar = _srstar(1.0, n)
        assert srstar == pytest.approx(approx, abs=0.06)


# --------------------------------------------------------------------------- #
# (b) PARITY vs the validated regime-hmm kernel (byte-exact)                  #
# --------------------------------------------------------------------------- #
def _load_regime_hmm_dsr() -> object:
    """Load regime-hmm's validated dsr.py in isolation (shim its _exceptions)."""
    shim = types.ModuleType("regimehmm")
    exc = types.ModuleType("regimehmm._exceptions")

    class _ShimError(Exception):
        pass

    exc.ValidationError = _ShimError  # type: ignore[attr-defined]
    sys.modules.setdefault("regimehmm", shim)
    sys.modules.setdefault("regimehmm._exceptions", exc)
    path = "/Users/fatihhekimoglu/projects/regime-hmm/src/regimehmm/evaluation/dsr.py"
    spec = importlib.util.spec_from_file_location("regimehmm.evaluation.dsr", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parity
def test_parity_with_regime_hmm_dsr() -> None:
    """quantcore PSR/DSR equal regime-hmm's validated dsr.py to 1e-10 on shared inputs."""
    try:
        rh = _load_regime_hmm_dsr()
    except (FileNotFoundError, ImportError):  # pragma: no cover - sibling repo absent
        pytest.skip("regime-hmm source not available for parity check")

    rng = np.random.default_rng(0)
    for _ in range(1000):
        sr = float(rng.uniform(-0.3, 0.3))
        n = int(rng.integers(5, 2000))
        sk = float(rng.uniform(-1, 1))
        ku = float(rng.uniform(2.5, 8))
        N = int(rng.integers(1, 5000))
        V = float(rng.uniform(0, 0.05))
        a = qc.probabilistic_sharpe_ratio(sr, n_obs=n, skew=sk, kurtosis=ku)
        b = rh.probabilistic_sharpe_ratio(sr, n_obs=n, skew=sk, kurtosis=ku)  # type: ignore[attr-defined]
        assert abs(a - b) <= _TOL
        a = qc.deflated_sharpe_ratio(
            sr, n_obs=n, n_trials=N, variance_of_trial_sharpes=V, skew=sk, kurtosis=ku
        )
        b = rh.deflated_sharpe_ratio(  # type: ignore[attr-defined]
            sr, n_obs=n, n_trials=N, variance_of_trial_sharpes=V, skew=sk, kurtosis=ku
        )
        assert abs(a - b) <= _TOL


# --------------------------------------------------------------------------- #
# (c) Property / sanity                                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.property
def test_psr_in_unit_interval() -> None:
    """PSR is always a probability in [0, 1]."""
    rng = np.random.default_rng(1)
    for _ in range(500):
        sr = float(rng.uniform(-0.5, 0.5))
        n = int(rng.integers(5, 1000))
        psr = qc.probabilistic_sharpe_ratio(sr, n_obs=n)
        assert 0.0 <= psr <= 1.0


@pytest.mark.property
def test_dsr_in_unit_interval() -> None:
    """DSR is always a probability in [0, 1]."""
    rng = np.random.default_rng(2)
    for _ in range(500):
        sr = float(rng.uniform(-0.5, 0.5))
        n = int(rng.integers(5, 1000))
        N = int(rng.integers(1, 1000))
        V = float(rng.uniform(0, 0.05))
        dsr = qc.deflated_sharpe_ratio(sr, n_obs=n, n_trials=N, variance_of_trial_sharpes=V)
        assert 0.0 <= dsr <= 1.0


@pytest.mark.property
def test_dsr_non_increasing_in_n_trials() -> None:
    """More trials raises the expected-max benchmark, so the DSR cannot increase."""
    prev = math.inf
    for n_trials in (1, 2, 5, 10, 50, 200, 1000):
        dsr = qc.deflated_sharpe_ratio(
            0.09, n_obs=400, n_trials=n_trials, variance_of_trial_sharpes=0.0012
        )
        assert dsr <= prev + 1e-15
        prev = dsr


@pytest.mark.property
def test_dsr_monotone_in_observed_sharpe() -> None:
    """The DSR is non-decreasing in the observed Sharpe (a better SR is better)."""
    prev = -math.inf
    for sr in (-0.1, 0.0, 0.05, 0.1, 0.2, 0.4):
        dsr = qc.deflated_sharpe_ratio(
            sr, n_obs=500, n_trials=50, variance_of_trial_sharpes=0.002
        )
        assert dsr >= prev - 1e-15
        prev = dsr


@pytest.mark.unit
def test_dsr_single_trial_equals_psr_against_zero() -> None:
    """With one trial the deflation benchmark collapses to zero (DSR == PSR)."""
    dsr = qc.deflated_sharpe_ratio(0.1, n_obs=250, n_trials=1, variance_of_trial_sharpes=0.04)
    psr = qc.probabilistic_sharpe_ratio(0.1, n_obs=250)
    assert dsr == pytest.approx(psr, abs=1e-12)


@pytest.mark.unit
def test_dsr_zero_variance_collapses_to_psr() -> None:
    """Zero cross-trial variance leaves the benchmark at zero (the V=0 bug exposed)."""
    dsr = qc.deflated_sharpe_ratio(0.1, n_obs=250, n_trials=50, variance_of_trial_sharpes=0.0)
    assert dsr == pytest.approx(qc.probabilistic_sharpe_ratio(0.1, n_obs=250), abs=1e-12)


@pytest.mark.unit
def test_dsr_validation_branches() -> None:
    """DSR rejects short samples, sub-1 trial counts, and negative variance."""
    with pytest.raises(ValidationError, match="n_obs >= 2"):
        qc.deflated_sharpe_ratio(0.1, n_obs=1, n_trials=5, variance_of_trial_sharpes=0.01)
    with pytest.raises(ValidationError, match="n_trials >= 1"):
        qc.deflated_sharpe_ratio(0.1, n_obs=250, n_trials=0, variance_of_trial_sharpes=0.01)
    with pytest.raises(ValidationError, match="variance_of_trial_sharpes >= 0"):
        qc.deflated_sharpe_ratio(0.1, n_obs=250, n_trials=5, variance_of_trial_sharpes=-0.01)


@pytest.mark.unit
def test_psr_rejects_excess_kurtosis_footgun() -> None:
    """A Gaussian with the WRONG (excess=0) kurtosis pushes the bracket variance bad."""
    with pytest.raises(ValidationError, match="non-positive variance"):
        # large skew drives 1 - skew*SR + (kurt-1)/4 SR^2 below zero
        qc.probabilistic_sharpe_ratio(2.0, n_obs=100, skew=5.0, kurtosis=3.0)
