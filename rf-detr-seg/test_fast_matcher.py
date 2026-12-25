"""Exactness of fast_matcher against rfdetr 1.12.1's own matcher (CPU, synthetic tensors at training shapes).

    python -m pytest -q test_fast_matcher.py      # needs torch, scipy, rfdetr==1.12.1
"""

import numpy as np
import pytest
import torch

import fast_matcher
from bench_fast_matcher import BATCH, GROUPS, QUERIES, _outputs_targets, _sizes
from rfdetr.models import _assignment
from rfdetr.models.matcher import HungarianMatcher

ORIGINAL_COMPACT = HungarianMatcher._assign_compact_cost_matrix
ORIGINAL_BUCKETED = _assignment.assign_many_bucketed


@pytest.fixture
def patched():
    fast_matcher.install(4)
    yield
    fast_matcher.uninstall()


def _same(expected, actual):
    assert len(expected) == len(actual)
    for (er, ec), (ar, ac) in zip(expected, actual):
        assert er.dtype == ar.dtype == torch.int64 and ec.dtype == ac.dtype == torch.int64
        assert torch.equal(er, ar) and torch.equal(ec, ac)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("quantized", [False, True])
def test_compact_solve_identical(patched, seed, quantized):
    rng = np.random.default_rng(seed)
    sizes = _sizes(rng)
    cost = torch.from_numpy(rng.standard_normal((QUERIES * GROUPS, sum(sizes))).astype(np.float32))
    if quantized:  # many exact ties: the tie-breaking must match too
        cost = torch.round(cost * 2) / 2
    _same(ORIGINAL_COMPACT(cost, sizes, GROUPS), HungarianMatcher._assign_compact_cost_matrix(cost, sizes, GROUPS))


def test_edge_cases(patched):
    rng = np.random.default_rng(7)
    sizes = [0, 5, 200, 250]  # empty image, few targets, targets == and > queries per group
    cost = torch.from_numpy(rng.random((QUERIES * 2, sum(sizes))).astype(np.float32))
    for groups in (1, 2):
        _same(ORIGINAL_COMPACT(cost, sizes, groups), HungarianMatcher._assign_compact_cost_matrix(cost, sizes, groups))
    with pytest.raises(ValueError):
        HungarianMatcher._assign_compact_cost_matrix(cost, sizes, 3)


@pytest.mark.parametrize("masks", [False, True])
def test_matcher_forward_identical(masks):
    """Whole HungarianMatcher.forward on CPU: compact path (no masks) and full-cartesian path (masks)."""
    matcher = HungarianMatcher(cost_class=2, cost_bbox=5, cost_giou=2, cost_mask_ce=5, cost_mask_dice=5)
    outputs, targets = _outputs_targets(11, masks)
    torch.manual_seed(0)  # the mask cost samples random points
    expected = matcher(outputs, targets, group_detr=GROUPS)
    fast_matcher.install(4)
    try:
        torch.manual_seed(0)
        actual = matcher(outputs, targets, group_detr=GROUPS)
    finally:
        fast_matcher.uninstall()
    _same(expected, actual)


def test_assign_many_bucketed_matches_rfdetr():
    """The CUDA-route replacement against rfdetr's own assign_many_bucketed (its SciPy backend on CPU)."""
    pytest.importorskip("torch_linear_assignment")
    rng = np.random.default_rng(3)
    sizes = _sizes(rng)
    layers = [torch.from_numpy(rng.standard_normal((QUERIES * GROUPS, sum(sizes))).astype(np.float32))
              for _ in range(3)]
    expected = ORIGINAL_BUCKETED(layers, sizes, GROUPS)
    fast_matcher.install(4)
    try:
        actual = _assignment.assign_many_bucketed(layers, sizes, GROUPS)
    finally:
        fast_matcher.uninstall()
    for e, a in zip(expected, actual):
        _same(e, a)


def test_install_uninstall_restores():
    fast_matcher.install(2)
    fast_matcher.install(3)  # idempotent re-install
    fast_matcher.uninstall()
    assert HungarianMatcher.__dict__["_assign_compact_cost_matrix"].__func__ is ORIGINAL_COMPACT
    assert _assignment.assign_many_bucketed is ORIGINAL_BUCKETED
