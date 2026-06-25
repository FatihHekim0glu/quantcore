"""Diebold-Mariano tests: published reference, the convention split, parity, gates."""

from __future__ import annotations

import importlib.util
import math
import sys
import types

import numpy as np
import pytest
from scipy import stats

import quantcore as qc
from quantcore import ValidationError

_TOL = 1e-10


@pytest.mark.parity
def test_dm_matches_closed_form_normal() -> None:
    """The Normal-reference DM equals d_bar / HAC_SE(d) with a 2*sf p-value."""
    rng = np.random.default_rng(8)
    a = rng.normal(0.001, 0.02, 400)
    b = rng.normal(0.0005, 0.02, 400)
    diff = a - b
    se = qc.newey_west_se(diff)
    stat_ref = float(np.mean(diff)) / se
    p_ref = 2.0 * (0.5 * math.erfc(abs(stat_ref) / math.sqrt(2.0)))
    stat, p = qc.diebold_mariano(a, b)
    assert stat == pytest.approx(stat_ref, abs=_TOL)
    assert p == pytest.approx(p_ref, abs=_TOL)


@pytest.mark.parity
def test_dm_t_reference_and_hln_match_closed_form() -> None:
    """reference='t' + hln_correction reproduces the volforecast convention exactly."""
    rng = np.random.default_rng(9)
    a = rng.normal(0.0, 1.0, 60)
    b = rng.normal(0.0, 1.0, 60)
    diff = a - b
    t = diff.size
    se = qc.newey_west_se(diff)
    stat = float(np.mean(diff)) / se * math.sqrt((t - 1) / t)
    p_ref = 2.0 * float(stats.t.sf(abs(stat), t - 1))
    stat_mine, p_mine = qc.diebold_mariano(a, b, reference="t", hln_correction=True)
    assert stat_mine == pytest.approx(stat, abs=_TOL)
    assert p_mine == pytest.approx(p_ref, abs=_TOL)


@pytest.mark.regression
def test_normal_and_t_conventions_differ_on_small_samples() -> None:
    """FLAGGED split: Normal and Student-t+HLN give DIFFERENT finite-sample p-values."""
    rng = np.random.default_rng(10)
    a = rng.normal(0.05, 1.0, 20)
    b = rng.normal(0.0, 1.0, 20)
    _, p_normal = qc.diebold_mariano(a, b)
    _, p_t = qc.diebold_mariano(a, b, reference="t", hln_correction=True)
    # They must NOT silently agree — the Student-t tail + HLN shrink combine to a
    # materially larger p-value on a 20-point sample.
    assert abs(p_normal - p_t) > 1e-3


# --------------------------------------------------------------------------- #
# Parity vs algo-system (the canonical Normal-reference DM)                   #
# --------------------------------------------------------------------------- #
def _load_algosystem_dm() -> object:
    asb = "/Users/fatihhekimoglu/projects/algo-system/src/algosystem"
    sys.modules.setdefault("algosystem", types.ModuleType("algosystem"))
    sys.modules.setdefault("algosystem.evaluation", types.ModuleType("algosystem.evaluation"))
    for name, rel in [
        ("algosystem._exceptions", "_exceptions.py"),
        ("algosystem._typing", "_typing.py"),
        ("algosystem.evaluation.hac", "evaluation/hac.py"),
    ]:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, f"{asb}/{rel}")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
    path = f"{asb}/evaluation/diebold_mariano.py"
    spec = importlib.util.spec_from_file_location("algosystem.evaluation.diebold_mariano", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parity
def test_parity_with_algosystem_dm() -> None:
    """The Normal-reference DM matches algo-system's validated DM to 1e-10."""
    try:
        dm = _load_algosystem_dm()
    except (FileNotFoundError, ImportError):  # pragma: no cover - sibling repo absent
        pytest.skip("algo-system source not available for parity check")
    rng = np.random.default_rng(12)
    for _ in range(500):
        n = int(rng.integers(5, 800))
        a = rng.normal(0.001, 0.02, n)
        b = rng.normal(0.0005, 0.02, n)
        s_ref, p_ref = dm.diebold_mariano(a, b)  # type: ignore[attr-defined]
        s, p = qc.diebold_mariano(a, b)
        assert abs(s - s_ref) <= _TOL
        assert abs(p - p_ref) <= _TOL


# --------------------------------------------------------------------------- #
# Degeneracy + the favours-a gate                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_identical_series_no_difference() -> None:
    """Pointwise-identical series give (0, 1) — no detectable difference."""
    x = np.array([0.01, -0.02, 0.03, 0.0, 0.015])
    assert qc.diebold_mariano(x, x) == (0.0, 1.0)


@pytest.mark.unit
def test_constant_nonzero_differential_raises() -> None:
    """A non-zero CONSTANT differential has an undefined (diverging) statistic."""
    a = np.array([0.02, 0.02, 0.02, 0.02, 0.02])
    b = np.array([0.01, 0.01, 0.01, 0.01, 0.01])
    with pytest.raises(ValidationError, match="zero dispersion"):
        qc.diebold_mariano(a, b)


@pytest.mark.unit
def test_dm_favours_a_sign_conventions() -> None:
    """The favours-a gate respects the greater_is_better flag and significance."""
    # performance series: a wins on a positive, significant statistic
    assert qc.dm_favours_a(2.5, 0.01, greater_is_better=True)
    assert not qc.dm_favours_a(-2.5, 0.01, greater_is_better=True)
    # loss series: a wins on a negative, significant statistic
    assert qc.dm_favours_a(-2.5, 0.01, greater_is_better=False)
    assert not qc.dm_favours_a(2.5, 0.01, greater_is_better=False)
    # insignificant: never favours a, regardless of sign
    assert not qc.dm_favours_a(5.0, 0.20, greater_is_better=True)


@pytest.mark.unit
def test_dm_rejects_mismatched_length() -> None:
    with pytest.raises(ValidationError, match="same length"):
        qc.diebold_mariano([0.1, 0.2, 0.3], [0.1, 0.2])
