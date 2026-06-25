"""PBO via CSCV tests: bounds, the overfit-detection sanity, parity, partition count."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from itertools import combinations

import numpy as np
import pytest

import quantcore as qc
from quantcore import ValidationError


@pytest.mark.unit
def test_pbo_in_unit_interval_and_partition_count() -> None:
    """PBO in [0, 1] and exactly C(S, S/2) partitions are evaluated."""
    rng = np.random.default_rng(16)
    perf = rng.normal(0, 0.02, (120, 5))
    res = qc.probability_of_backtest_overfitting(perf, n_splits=8)
    assert 0.0 <= res.pbo <= 1.0
    assert res.n_partitions == math.comb(8, 4)
    assert res.n_configs == 5
    assert res.n_splits == 8
    assert res.logits.shape == (res.n_partitions,)


@pytest.mark.property
def test_pbo_high_for_pure_noise_selection() -> None:
    """Pure-noise configs: the IS-best is no better than chance OOS -> PBO near 0.5+.

    With independent-noise configurations there is no genuine skill, so the
    in-sample winner is a coin-flip out of sample; the PBO should be substantial
    (well above a trivially-low value), reflecting that selection is overfitting.
    """
    rng = np.random.default_rng(17)
    perf = rng.normal(0, 0.02, (240, 10))
    res = qc.probability_of_backtest_overfitting(perf, n_splits=10)
    assert res.pbo >= 0.3


@pytest.mark.regression
def test_pbo_low_for_one_genuinely_dominant_config() -> None:
    """A configuration with a real, persistent edge yields a LOW PBO.

    One column carries a genuine positive drift in every block; it should remain
    the OOS best whenever it is the IS best, so the PBO (fraction landing in the
    bottom OOS half) is low.
    """
    rng = np.random.default_rng(18)
    noise = rng.normal(0, 0.02, (240, 6))
    # Column 0 has a persistent positive drift (a real edge), tiny vol.
    noise[:, 0] = 0.01 + rng.normal(0, 0.002, 240)
    res = qc.probability_of_backtest_overfitting(noise, n_splits=10)
    assert res.pbo < 0.5


def _load_algosystem_pbo() -> object:
    asb = "/Users/fatihhekimoglu/projects/algo-system/src/algosystem"
    sys.modules.setdefault("algosystem", types.ModuleType("algosystem"))
    sys.modules.setdefault("algosystem.evaluation", types.ModuleType("algosystem.evaluation"))
    for name, rel in [
        ("algosystem._exceptions", "_exceptions.py"),
        ("algosystem._typing", "_typing.py"),
    ]:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, f"{asb}/{rel}")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
    path = f"{asb}/evaluation/pbo.py"
    name = "algosystem.evaluation.pbo"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Register BEFORE exec so the module's frozen dataclass can resolve
    # ``cls.__module__`` during class creation (dataclasses looks it up in
    # ``sys.modules``).
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parity
def test_parity_with_algosystem_pbo() -> None:
    """PBO matches algo-system's validated CSCV to 1e-10 on shared matrices."""
    try:
        ref = _load_algosystem_pbo()
    except (FileNotFoundError, ImportError):  # pragma: no cover - sibling repo absent
        pytest.skip("algo-system source not available for parity check")
    rng = np.random.default_rng(19)
    for _ in range(30):
        T = int(rng.integers(40, 200))
        N = int(rng.integers(2, 8))
        perf = rng.normal(0, 0.02, (T, N))
        a = qc.probability_of_backtest_overfitting(perf, n_splits=8)
        b = ref.probability_of_backtest_overfitting(perf, n_splits=8)  # type: ignore[attr-defined]
        assert abs(a.pbo - b.pbo) <= 1e-10


@pytest.mark.unit
def test_pbo_validation_branches() -> None:
    rng = np.random.default_rng(20)
    with pytest.raises(ValidationError, match="must be 2-D"):
        qc.probability_of_backtest_overfitting(rng.normal(0, 1, 100))
    with pytest.raises(ValidationError, match=">= 2 configurations"):
        qc.probability_of_backtest_overfitting(rng.normal(0, 1, (100, 1)))
    with pytest.raises(ValidationError, match="even and >= 2"):
        qc.probability_of_backtest_overfitting(rng.normal(0, 1, (100, 4)), n_splits=7)
    with pytest.raises(ValidationError, match="non-finite"):
        bad = rng.normal(0, 1, (100, 4))
        bad[0, 0] = np.nan
        qc.probability_of_backtest_overfitting(bad)


@pytest.mark.unit
def test_to_dict_is_json_serializable() -> None:
    """The PBOResult.to_dict renders the logits as a plain list of floats."""
    rng = np.random.default_rng(21)
    res = qc.probability_of_backtest_overfitting(rng.normal(0, 0.02, (120, 4)), n_splits=8)
    d = res.to_dict()
    assert isinstance(d["logits"], list)
    assert all(isinstance(x, float) for x in d["logits"])
    assert len(d["logits"]) == len(list(combinations(range(8), 4)))
