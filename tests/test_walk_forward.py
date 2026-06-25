"""Purged + embargoed walk-forward fold tests: leakage-free geometry."""

from __future__ import annotations

import itertools

import pytest

import quantcore as qc
from quantcore import ValidationError


@pytest.mark.unit
def test_no_train_test_overlap_and_gap_is_purge_plus_embargo() -> None:
    """Every fold leaves exactly purge+embargo rows between train end and test start."""
    folds = list(
        qc.purged_walk_forward_folds(
            200, train_size=60, test_size=20, purge=1, embargo=1
        )
    )
    assert folds
    for f in folds:
        assert f.train_end <= f.test_start
        assert f.test_start - f.train_end == 1 + 1  # purge + embargo
        # no overlap: train window strictly precedes the purged gap
        assert f.train_start < f.train_end <= f.test_start < f.test_end


@pytest.mark.unit
def test_rolling_windows_are_full_length() -> None:
    """Non-anchored folds always have a full train_size in-sample window."""
    for f in qc.purged_walk_forward_folds(300, train_size=80, test_size=20, purge=2, embargo=3):
        assert f.train_end - f.train_start == 80


@pytest.mark.unit
def test_anchored_windows_start_at_zero() -> None:
    """Anchored folds use an expanding window that always starts at row 0."""
    for f in qc.purged_walk_forward_folds(
        300, train_size=80, test_size=20, anchored=True
    ):
        assert f.train_start == 0


@pytest.mark.unit
def test_first_fold_geometry() -> None:
    """The first test window opens at train_size + purge + embargo."""
    folds = list(
        qc.purged_walk_forward_folds(100, train_size=50, test_size=10, purge=1, embargo=2)
    )
    assert folds[0].test_start == 50 + 1 + 2
    assert folds[0].test_end == 50 + 1 + 2 + 10


@pytest.mark.unit
def test_default_step_is_non_overlapping_test_folds() -> None:
    """With the default step the test folds tile contiguously (no overlap, no gap)."""
    folds = list(qc.purged_walk_forward_folds(200, train_size=40, test_size=20))
    for prev, nxt in itertools.pairwise(folds):
        assert nxt.test_start == prev.test_end


@pytest.mark.unit
def test_too_short_raises() -> None:
    with pytest.raises(ValidationError, match="too short for one fold"):
        list(qc.purged_walk_forward_folds(50, train_size=60, test_size=20))


@pytest.mark.unit
def test_validation_branches() -> None:
    with pytest.raises(ValidationError, match="train_size must be >= 1"):
        list(qc.purged_walk_forward_folds(100, train_size=0, test_size=10))
    with pytest.raises(ValidationError, match="test_size must be >= 1"):
        list(qc.purged_walk_forward_folds(100, train_size=10, test_size=0))
    with pytest.raises(ValidationError, match="purge and embargo must be >= 0"):
        list(qc.purged_walk_forward_folds(100, train_size=10, test_size=10, purge=-1))
    with pytest.raises(ValidationError, match="step must be >= 1"):
        list(qc.purged_walk_forward_folds(100, train_size=10, test_size=10, step=0))
