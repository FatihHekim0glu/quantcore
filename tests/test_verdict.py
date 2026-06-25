"""Edge-verdict truth-table tests (the canonical gate)."""

from __future__ import annotations

import itertools

import pytest

import quantcore as qc
from quantcore import ValidationError, Verdict


@pytest.mark.regression
def test_truth_table_all_combinations() -> None:
    """EDGE iff (DM significant) AND (DSR >= 1-alpha) AND (PBO < 0.5, if supplied)."""
    for dm, dsr, pbo in itertools.product(
        [True, False],
        [0.97, 0.93],  # above / below 0.95 (the 1 - 0.05 gate)
        [0.3, 0.6, None],
    ):
        res = qc.edge_verdict(
            dm_significant=dm,
            deflated_sharpe=dsr,
            n_effective_trials=12,
            pbo=pbo,
            alpha=0.05,
        )
        dsr_ok = dsr >= 0.95
        pbo_ok = True if pbo is None else pbo < 0.5
        expected = dm and dsr_ok and pbo_ok
        assert res.edge is expected
        assert res.verdict == (Verdict.EDGE if expected else Verdict.NO_ROBUST_EDGE)


@pytest.mark.unit
def test_dsr_gate_is_one_minus_alpha_not_positive() -> None:
    """The DSR gate is >= 1-alpha (0.95), NOT > 0 (the load-bearing fix)."""
    # A positive-but-sub-0.95 DSR with everything else passing must NOT be an edge.
    res = qc.edge_verdict(dm_significant=True, deflated_sharpe=0.80, n_effective_trials=5, pbo=0.2)
    assert res.edge is False
    # Exactly at the threshold is an edge (the gate is >=).
    res = qc.edge_verdict(dm_significant=True, deflated_sharpe=0.95, n_effective_trials=5, pbo=0.2)
    assert res.edge is True


@pytest.mark.unit
def test_alpha_moves_the_dsr_threshold() -> None:
    """A stricter alpha raises the DSR confidence bar (1 - alpha)."""
    res = qc.edge_verdict(
        dm_significant=True, deflated_sharpe=0.96, n_effective_trials=5, pbo=0.2, alpha=0.01
    )
    # 0.96 < 1 - 0.01 = 0.99 -> not an edge at alpha=0.01
    assert res.edge is False
    assert res.dsr_threshold == pytest.approx(0.99)


@pytest.mark.unit
def test_pbo_none_skips_the_pbo_gate() -> None:
    """No grid (pbo=None) means the PBO gate is skipped, not failed."""
    res = qc.edge_verdict(dm_significant=True, deflated_sharpe=0.97, n_effective_trials=5, pbo=None)
    assert res.edge is True
    assert res.pbo is None


@pytest.mark.unit
def test_pbo_at_half_blocks_edge() -> None:
    """PBO == 0.5 is NOT below 0.5, so it blocks the edge (gate is strict <)."""
    res = qc.edge_verdict(dm_significant=True, deflated_sharpe=0.97, n_effective_trials=5, pbo=0.5)
    assert res.edge is False


@pytest.mark.unit
def test_to_dict_serializes_verdict_value() -> None:
    res = qc.edge_verdict(dm_significant=True, deflated_sharpe=0.97, n_effective_trials=5, pbo=0.2)
    d = res.to_dict()
    assert d["verdict"] == "edge"
    assert d["edge"] is True


@pytest.mark.unit
def test_validation_branches() -> None:
    with pytest.raises(ValidationError, match="deflated_sharpe must be finite"):
        qc.edge_verdict(dm_significant=True, deflated_sharpe=float("nan"), n_effective_trials=5)
    with pytest.raises(ValidationError, match="alpha must be in"):
        qc.edge_verdict(dm_significant=True, deflated_sharpe=0.9, n_effective_trials=5, alpha=1.5)
    with pytest.raises(ValidationError, match="n_effective_trials must be >= 1"):
        qc.edge_verdict(dm_significant=True, deflated_sharpe=0.9, n_effective_trials=0)
    with pytest.raises(ValidationError, match="pbo must be a finite probability"):
        qc.edge_verdict(dm_significant=True, deflated_sharpe=0.9, n_effective_trials=5, pbo=1.5)
