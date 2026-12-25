"""Opt-in parallel Hungarian solve for rfdetr 1.12.1 training (``--parallel-matcher N``).

rfdetr's ``HungarianMatcher`` builds its cost matrices on the GPU and then solves one assignment problem per
(group, image): with ``group_detr=13`` and batch 8 that is 104 problems per matcher call, and ``SetCriterion``
calls the matcher once per decoder layer plus the encoder proposals (6 calls per step for Seg Medium). The
problems leave the matcher through two functions, and this module replaces both:

* ``HungarianMatcher._assign_compact_cost_matrix``: SciPy ``linear_sum_assignment`` in a serial Python loop.
  rfdetr uses it off CUDA and on the full-cartesian fallback path.
* ``rfdetr.models._assignment.assign_many_bucketed``: rfdetr's CUDA route (the masks-present hybrid path and
  the detection-only compact/``_match_many`` paths). It pads all problems to one shape and solves them with
  ``torch_linear_assignment`` -- a Triton kernel with one single-warp program per problem when Triton is
  available (it is in the NGC 26.10 image on Thor), otherwise the same serial SciPy loop.

The replacement copies each cost matrix to the host once (all layers of a call in one ``.cpu()``) and solves
every (layer, group, image) problem of the call with SciPy in a thread pool. SciPy's ``linear_sum_assignment``
releases the GIL around its C++ solver, so threads run the solves truly in parallel; a process pool would only
add pickling of the matrices. Each problem gets exactly the cost values and the call the original SciPy path
makes, and the per-image results are concatenated in the original group order, so the output is identical to
rfdetr's SciPy path. Against the Triton kernel (fp32 potentials, padded problems) both are optimal assignments,
but a near-tie can resolve differently; ``bench_fast_matcher.py --device cuda`` reports the agreement.

Usage (before the model is built)::

    import fast_matcher
    fast_matcher.install(8)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from rfdetr.models import _assignment
from rfdetr.models.matcher import HungarianMatcher

_EXECUTOR: ThreadPoolExecutor | None = None
_ORIGINALS: dict[str, object] = {}


def _group_width(num_queries: int, group_detr: int) -> int:
    if num_queries % group_detr != 0:
        raise ValueError(f"num_queries ({num_queries}) must be divisible by group_detr ({group_detr})")
    return num_queries // group_detr


def _solve_matrices(cost_matrices: list[np.ndarray], sizes: list[int], group_detr: int):
    """Solve every (matrix, group, image) problem in the pool; return per-matrix lists of per-image index pairs."""
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    widths = [_group_width(matrix.shape[0], group_detr) for matrix in cost_matrices]
    blocks = [
        matrix[group * width : (group + 1) * width, offsets[image] : offsets[image + 1]]
        for matrix, width in zip(cost_matrices, widths)
        for group in range(group_detr)
        for image in range(len(sizes))
    ]
    solved = list(_EXECUTOR.map(linear_sum_assignment, blocks)) if _EXECUTOR else list(map(linear_sum_assignment, blocks))

    results = []
    per_matrix = group_detr * len(sizes)
    for matrix_index, width in enumerate(widths):
        matrix_solved = solved[matrix_index * per_matrix : (matrix_index + 1) * per_matrix]
        layer = []
        for image in range(len(sizes)):
            pairs = [matrix_solved[group * len(sizes) + image] for group in range(group_detr)]
            rows = np.concatenate([pair[0] + width * group for group, pair in enumerate(pairs)])
            cols = np.concatenate([pair[1] for pair in pairs])
            layer.append((torch.as_tensor(rows, dtype=torch.int64), torch.as_tensor(cols, dtype=torch.int64)))
        results.append(layer)
    return results


def assign_compact_cost_matrix(cost_matrix: torch.Tensor, sizes: list[int], group_detr: int):
    """Drop-in for ``HungarianMatcher._assign_compact_cost_matrix`` (host tensor in, same output)."""
    return _solve_matrices([cost_matrix.numpy()], sizes, group_detr)[0]


def assign_many_bucketed(cost_matrices: list[torch.Tensor], sizes: list[int], group_detr: int):
    """Drop-in for ``rfdetr.models._assignment.assign_many_bucketed``: one host copy, threaded SciPy solve."""
    for matrix in cost_matrices:
        _group_width(matrix.shape[0], group_detr)
    if len(cost_matrices) > 1 and len({tuple(matrix.shape) for matrix in cost_matrices}) == 1:
        host = list(torch.stack(cost_matrices).cpu().numpy())
    else:
        host = [matrix.cpu().numpy() for matrix in cost_matrices]
    return _solve_matrices(host, sizes, group_detr)


def install(num_threads: int) -> None:
    """Route rfdetr's Hungarian solves through a ``num_threads`` pool. Idempotent; ``num_threads <= 0`` uninstalls."""
    global _EXECUTOR
    uninstall()
    if num_threads <= 0:
        return
    _ORIGINALS["compact"] = HungarianMatcher.__dict__["_assign_compact_cost_matrix"]
    _ORIGINALS["bucketed"] = _assignment.assign_many_bucketed
    _EXECUTOR = ThreadPoolExecutor(max_workers=num_threads, thread_name_prefix="lsa")
    HungarianMatcher._assign_compact_cost_matrix = staticmethod(assign_compact_cost_matrix)
    _assignment.assign_many_bucketed = assign_many_bucketed


def uninstall() -> None:
    """Restore rfdetr's original solve functions."""
    global _EXECUTOR
    if "compact" in _ORIGINALS:
        HungarianMatcher._assign_compact_cost_matrix = _ORIGINALS.pop("compact")
        _assignment.assign_many_bucketed = _ORIGINALS.pop("bucketed")
    if _EXECUTOR is not None:
        _EXECUTOR.shutdown(wait=True)
        _EXECUTOR = None
