"""HAC / Newey-West tests: lag-0 iid reduction, LRV vs SE convention, parity."""

from __future__ import annotations

import importlib.util
import sys
import types

import numpy as np
import pytest

import quantcore as qc
from quantcore import ValidationError

_TOL = 1e-10


@pytest.mark.property
def test_lag_zero_reduces_to_iid_variance() -> None:
    """At lag 0 the long-run variance is exactly the (1/T-divisor) sample variance."""
    rng = np.random.default_rng(4)
    for _ in range(200):
        n = int(rng.integers(5, 500))
        x = rng.normal(0, 1, n)
        centred = x - x.mean()
        gamma0 = float(np.dot(centred, centred) / n)  # 1/T divisor, not ddof=1
        assert qc.newey_west_lrv(x, lag=0) == pytest.approx(gamma0, abs=1e-12)


@pytest.mark.property
def test_se_is_lrv_over_t_sqrt() -> None:
    """newey_west_se = sqrt(newey_west_lrv / T) for every series and lag."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        n = int(rng.integers(5, 500))
        x = rng.normal(0, 1, n) + np.concatenate([[0.0], 0.5 * rng.normal(0, 1, n - 1)])
        lrv = qc.newey_west_lrv(x)
        se = qc.newey_west_se(x)
        assert se == pytest.approx(np.sqrt(lrv / n), abs=1e-12)


@pytest.mark.unit
def test_andrews_lag_formula() -> None:
    """Andrews lag = ceil(4 (T/100)^(2/9))."""
    assert qc.andrews_lag(100) == 4
    assert qc.andrews_lag(1) >= 0


@pytest.mark.unit
def test_lrv_nonnegative_and_floored() -> None:
    """The LRV is floored at 0 even when autocovariances would push it negative."""
    # A strongly mean-reverting (negatively autocorrelated) series.
    x = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    assert qc.newey_west_lrv(x) >= 0.0


@pytest.mark.unit
def test_rejects_short_and_negative_lag() -> None:
    with pytest.raises(ValidationError, match="at least two finite"):
        qc.newey_west_se([1.0])
    with pytest.raises(ValidationError, match="non-negative"):
        qc.newey_west_lrv([1.0, 2.0, 3.0], lag=-1)


# --------------------------------------------------------------------------- #
# Parity vs fed-causal (the "parity to reference holds to 1e-10" source)      #
# --------------------------------------------------------------------------- #
def _load_fedcausal_hac() -> object:
    exc = types.ModuleType("fedcausal._exceptions")

    class _ShimError(Exception):
        pass

    exc.ValidationError = _ShimError  # type: ignore[attr-defined]
    sys.modules.setdefault("fedcausal", types.ModuleType("fedcausal"))
    sys.modules.setdefault("fedcausal._exceptions", exc)
    path = "/Users/fatihhekimoglu/projects/fed-causal/src/fedcausal/evaluation/hac.py"
    spec = importlib.util.spec_from_file_location("fedcausal.evaluation.hac", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parity
def test_parity_with_fedcausal_hac() -> None:
    """newey_west_se matches fed-causal's validated HAC to 1e-10."""
    try:
        fc = _load_fedcausal_hac()
    except (FileNotFoundError, ImportError):  # pragma: no cover - sibling repo absent
        pytest.skip("fed-causal source not available for parity check")
    rng = np.random.default_rng(6)
    for _ in range(500):
        n = int(rng.integers(5, 1000))
        x = rng.normal(0, 1, n) + np.concatenate([[0.0], 0.5 * rng.normal(0, 1, n - 1)])
        assert abs(qc.newey_west_se(x) - fc.newey_west_se(x)) <= _TOL  # type: ignore[attr-defined]
        assert qc.andrews_lag(n) == fc.andrews_lag(n)  # type: ignore[attr-defined]
