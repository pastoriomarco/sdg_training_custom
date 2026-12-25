"""Time per HungarianMatcher call: rfdetr 1.12.1 original vs fast_matcher with N threads.

Shapes as in Seg Medium training: batch 8, 200 queries x 13 groups, 60-120 targets per image, 25 classes.

  python bench_fast_matcher.py                       # CPU: solve only + whole matcher call (no masks)
  python bench_fast_matcher.py --masks               # CPU, with mask costs (full-cartesian path)
  python bench_fast_matcher.py --device cuda --masks # Thor: original = rfdetr's CUDA route (Triton kernel)

"solve" times only the assignment step of one matcher call (104 problems from one host cost matrix);
"matcher" times the whole HungarianMatcher.forward. On CUDA the script also reports how many per-image
assignments differ between the original solver and the patched SciPy solve (both are optimal; only near-ties
can resolve differently).
"""

import argparse
import statistics
import time

import numpy as np
import torch

import fast_matcher
from rfdetr.models.matcher import HungarianMatcher

BATCH, QUERIES, GROUPS, CLASSES = 8, 200, 13, 25


def _sizes(rng):
    return [int(s) for s in rng.integers(60, 121, BATCH)]


def _outputs_targets(seed, masks, mask_hw=27):
    gen = torch.Generator().manual_seed(seed)
    sizes = _sizes(np.random.default_rng(seed))
    q = QUERIES * GROUPS
    outputs = {
        "pred_logits": torch.randn(BATCH, q, CLASSES, generator=gen),
        "pred_boxes": torch.rand(BATCH, q, 4, generator=gen) * 0.5 + 0.25,
    }
    targets = []
    for n in sizes:
        t = {"labels": torch.randint(0, CLASSES, (n,), generator=gen),
             "boxes": torch.rand(n, 4, generator=gen) * 0.5 + 0.25}
        if masks:
            t["masks"] = torch.rand(n, mask_hw * 4, mask_hw * 4, generator=gen) > 0.5
        targets.append(t)
    if masks:
        outputs["pred_masks"] = torch.randn(BATCH, q, mask_hw, mask_hw, generator=gen)
    return outputs, targets


def _time(fn, repeats, sync):
    fn()  # warm-up (Triton compile, pool start)
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8, 12])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--masks", action="store_true")
    ap.add_argument("--mask-hw", type=int, default=108, help="pred_masks side (Seg Medium: 432/4 = 108)")
    a = ap.parse_args()
    device = torch.device(a.device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    matcher = HungarianMatcher(cost_class=2, cost_bbox=5, cost_giou=2, cost_mask_ce=5, cost_mask_dice=5).to(device)
    outputs, targets = _outputs_targets(0, a.masks, a.mask_hw if a.masks else 27)
    outputs = {k: v.to(device) for k, v in outputs.items()}
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    sizes = [len(t["boxes"]) for t in targets]
    cost = torch.randn(200 * GROUPS, sum(sizes))  # host matrix for the solve-only timing

    def run_matcher():
        torch.manual_seed(0)
        return matcher(outputs, targets, group_detr=GROUPS)

    def run_solve():
        return HungarianMatcher._assign_compact_cost_matrix(cost, sizes, GROUPS)

    print(f"device={device} masks={a.masks} targets/image={sizes} torch threads={torch.get_num_threads()}")
    solve_ms, _ = _time(run_solve, a.repeats, lambda: None)
    call_ms, reference = _time(run_matcher, a.repeats, sync)
    print(f"{'variant':>12} {'solve ms':>9} {'matcher ms':>11} {'speed-up':>9} {'differing images':>17}")
    print(f"{'original':>12} {solve_ms:9.1f} {call_ms:11.1f} {1.0:9.2f}")
    for n in a.threads:
        fast_matcher.install(n)
        try:
            s_ms, _ = _time(run_solve, a.repeats, lambda: None)
            c_ms, result = _time(run_matcher, a.repeats, sync)
        finally:
            fast_matcher.uninstall()
        differing = sum(not (torch.equal(r0.cpu(), r1) and torch.equal(c0.cpu(), c1))
                        for (r0, c0), (r1, c1) in zip(reference, result))
        print(f"{f'{n} threads':>12} {s_ms:9.1f} {c_ms:11.1f} {call_ms / c_ms:9.2f} {differing:>10}/{len(sizes)}")


if __name__ == "__main__":
    main()
