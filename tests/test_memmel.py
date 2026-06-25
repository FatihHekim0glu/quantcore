"""Jobson-Korkie-Memmel tests: closed-form oracle, parity, degeneracy."""

from __future__ import annotations

import importlib.util
import math
import sys
import types

import numpy as np
import pytest

import quantcore as qc
from quantcore import ValidationError

_TOL = 1e-10


def _jkm_ref(a: np.ndarray, b: np.ndarray) -> float:
    """Independent Memmel (2003) closed form on per-observation Sharpes."""
    t = a.size
    sr_a = float(np.mean(a)) / float(np.std(a, ddof=1))
    sr_b = float(np.mean(b)) / float(np.std(b, ddof=1))
    rho = float(np.corrcoef(a, b)[0, 1])
    var_diff = (
        2.0 - 2.0 * rho + 0.5 * (sr_a**2 + sr_b**2 - 2.0 * sr_a * sr_b * rho**2)
    ) / t
    z = (sr_a - sr_b) / math.sqrt(var_diff)
    return 2.0 * (0.5 * math.erfc(abs(z) / math.sqrt(2.0)))


@pytest.mark.parity
def test_jkm_matches_closed_form() -> None:
    """JKM matches the independent Memmel closed form to 1e-10."""
    rng = np.random.default_rng(13)
    for _ in range(300):
        n = int(rng.integers(5, 500))
        a = rng.normal(0.001, 0.02, n)
        b = rng.normal(0.0008, 0.018, n) + 0.3 * rng.normal(0, 0.02, n)
        assert abs(qc.jobson_korkie_memmel(a, b) - _jkm_ref(a, b)) <= _TOL


def _load_hrp_comparison() -> object:
    base = "/Users/fatihhekimoglu/projects/hrp-portfolio/src/hrp"
    sys.modules.setdefault("hrp", types.ModuleType("hrp"))
    sys.modules.setdefault("hrp.evaluation", types.ModuleType("hrp.evaluation"))
    for name, rel in [
        ("hrp._exceptions", "_exceptions.py"),
        ("hrp._constants", "_constants.py"),
        ("hrp._rng", "_rng.py"),
        ("hrp._typing", "_typing.py"),
        ("hrp._validation", "_validation.py"),
    ]:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, f"{base}/{rel}")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
    path = f"{base}/evaluation/comparison.py"
    name = "hrp.evaluation.comparison"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Register BEFORE exec so the module's frozen dataclass can resolve
    # ``cls.__module__`` during class creation.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parity
def test_parity_with_hrp_jkm() -> None:
    """JKM matches hrp-portfolio's validated implementation to 1e-10."""
    try:
        hrp = _load_hrp_comparison()
    except (FileNotFoundError, ImportError):  # pragma: no cover - sibling repo absent
        pytest.skip("hrp-portfolio source not available for parity check")
    rng = np.random.default_rng(14)
    for _ in range(300):
        n = int(rng.integers(5, 500))
        a = rng.normal(0.001, 0.02, n)
        b = rng.normal(0.0008, 0.018, n) + 0.3 * rng.normal(0, 0.02, n)
        p_hrp = hrp.jobson_korkie_memmel(a, b)  # type: ignore[attr-defined]
        assert abs(qc.jobson_korkie_memmel(a, b) - p_hrp) <= _TOL


@pytest.mark.unit
def test_equal_sharpes_high_pvalue() -> None:
    """Two draws from the same distribution give a high (insignificant) p-value."""
    rng = np.random.default_rng(15)
    a = rng.normal(0.001, 0.02, 1000)
    b = rng.normal(0.001, 0.02, 1000)
    assert qc.jobson_korkie_memmel(a, b) > 0.05


@pytest.mark.unit
def test_degenerate_series_returns_one() -> None:
    """A zero-variance series leaves the Sharpe difference ill-defined -> p = 1."""
    a = np.array([0.01, 0.01, 0.01, 0.01, 0.01])
    b = np.array([0.02, -0.01, 0.03, 0.0, 0.01])
    assert qc.jobson_korkie_memmel(a, b) == 1.0


@pytest.mark.unit
def test_rejects_short_sample() -> None:
    with pytest.raises(ValidationError, match="at least 3"):
        qc.jobson_korkie_memmel([0.1, 0.2], [0.1, 0.3])
