"""Budgeted short training run of RF-DETR-Seg for fair speed/quality comparisons, then the pile benchmark.

rfdetr's own training (RFDETRSeg*.train, Lightning) with three harness changes:
  - short "epochs": Lightning limit_train_batches = --epoch-images / --batch over the shuffled full train split, so
    validation (on the reduced valid/ of make_sweep_dataset.py) gives a curve every --epoch-images images and no image
    repeats before the whole split has been seen;
  - a fixed TRAINING wall-time budget (--budget-min, validation time excluded): when it is used up mid-epoch the run
    stops and Lightning runs one last validation (its should_stop path), so every config trains the same time;
  - constant learning rate as in the baseline (rfdetr's step schedule drops only after 100 epochs), no early stop.

Then evaluate_piles: eval_rfdetr_seg_on_coco.py on the 100 pile images (stretch, tiles_join) with the best checkpoint.
Writes <out>/sweep_result.json (it/s, images/s, minutes, val curve vs wall time, pile AP, peak memory).

  python sweep_rfdetr_train.py --name m_g3_q200 --dataset /work/datasets/markers_crops720_sweep \\
      --out /work/sweep/runs/m_g3_q200 --size medium --group-detr 3 --budget-min 40
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch
from pytorch_lightning import Callback

import rfdetr
import rfdetr.training as rft

SIZES = {"nano": rfdetr.RFDETRSegNano, "small": rfdetr.RFDETRSegSmall, "medium": rfdetr.RFDETRSegMedium,
         "large": rfdetr.RFDETRSegLarge}
HERE = os.path.dirname(os.path.abspath(__file__))


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


class BudgetCallback(Callback):
    def __init__(self, a, result):
        self.a, self.r = a, result
        self.budget = a.budget_min * 60 if a.budget_min > 0 else float("inf")
        self.val_time = 0.0
        self.steps = 0
        self.min_avail = mem_available_gb()

    def train_time(self):
        return time.perf_counter() - self.t0 - self.val_time

    def on_train_start(self, trainer, pl_module):
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        self.r["curve"] = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.steps += 1
        if self.steps % 50 == 0:
            self.min_avail = min(self.min_avail, mem_available_gb())
        if self.train_time() >= self.budget and not trainer.should_stop:
            trainer.should_stop = True  # Lightning validates once more, then ends fit

    def on_validation_start(self, trainer, pl_module):
        self.v0 = time.perf_counter()

    def on_validation_end(self, trainer, pl_module):
        dt = time.perf_counter() - self.v0
        self.val_time += dt
        m = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("val/") and v.numel() == 1}
        self.r["curve"].append({"train_min": self.train_time() / 60, "wall_min": (time.perf_counter() - self.t0) / 60,
                                "steps": self.steps, "images": self.steps * self.a.batch, "val_s": dt, **m})
        self.summarize()
        print(f"[sweep] {self.r['curve'][-1]}", flush=True)

    def summarize(self):
        tt = self.train_time()
        self.r["train"] = {"train_min": tt / 60, "val_min_total": self.val_time / 60, "microbatches": self.steps,
                           "images": self.steps * self.a.batch, "it_per_s": self.steps / tt,
                           "img_per_s": self.steps * self.a.batch / tt,
                           "max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
                           "max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
                           "min_MemAvailable_gb": self.min_avail}
        with open(os.path.join(self.a.out, "sweep_result.json"), "w") as f:
            json.dump(self.r, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="medium", choices=SIZES)
    ap.add_argument("--resolution", type=int, default=720)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--group-detr", type=int, default=13)
    ap.add_argument("--num-queries", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--multi-scale", default="per-batch", help="rfdetr multi_scale: per-batch (default) or off")
    ap.add_argument("--budget-min", type=float, default=40, help="training-time budget; 0 = none (use --epochs)")
    ap.add_argument("--epoch-images", type=int, default=2000, help="images per short epoch; 0 = full train split")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--extra", default="{}", help="JSON dict of further rfdetr train() keyword arguments")
    ap.add_argument("--model-extra", default="{}", help="JSON dict of further rfdetr model keyword arguments")
    ap.add_argument("--pile-coco", default="/data/markers_piles_v1/coco")
    ap.add_argument("--pile-images", type=int, default=100)
    ap.add_argument("--skip-train", action="store_true", help="only the pile evaluation of an existing run")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rpath = os.path.join(a.out, "sweep_result.json")
    result = json.load(open(rpath)) if a.skip_train and os.path.exists(rpath) else {"name": a.name, "args": vars(a)}

    if not a.skip_train:
        cb = BudgetCallback(a, result)
        orig_build = rft.build_trainer

        def build_trainer(tc, mc, **kw):
            kw["extra_callbacks"] = list(kw.get("extra_callbacks", ())) + [cb]
            if a.epoch_images > 0:
                kw["limit_train_batches"] = max(1, a.epoch_images // a.batch)
            kw["num_sanity_val_steps"] = 0
            return orig_build(tc, mc, **kw)
        rft.build_trainer = build_trainer

        mk = {"group_detr": a.group_detr, "resolution": a.resolution, **json.loads(a.model_extra)}
        if a.num_queries:
            mk.update(num_queries=a.num_queries, num_select=a.num_queries)
        model = SIZES[a.size](**mk)
        t0 = time.perf_counter()
        model.train(dataset_dir=a.dataset, output_dir=a.out, epochs=a.epochs, batch_size=a.batch,
                    grad_accum_steps=a.grad_accum, lr=a.lr, num_workers=a.workers, multi_scale=a.multi_scale,
                    early_stopping=False, checkpoint_interval=1000, progress_bar=None, **json.loads(a.extra))
        result["fit_wall_min"] = (time.perf_counter() - t0) / 60
        cb.summarize()
        del model
        torch.cuda.empty_cache()

    ckpt = os.path.join(a.out, "checkpoint_best_total.pth")
    pile_json = os.path.join(a.out, "eval_piles_100.json")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, os.path.join(HERE, "eval_rfdetr_seg_on_coco.py"), "--coco-dir", a.pile_coco,
                    "--checkpoint", ckpt, "--size", a.size, "--class-names", os.path.join(HERE, "classes_unique.txt"),
                    "--modes", "stretch", "tiles_join", "--max-images", str(a.pile_images), "--out", pile_json],
                   check=True, stdout=open(os.path.join(a.out, "eval_piles_100.log"), "w"), stderr=subprocess.STDOUT)
    pile = json.load(open(pile_json))
    result["pile"] = {m: {"segm_AP": e["segm"]["stats"]["AP"], "segm_AP50": e["segm"]["stats"]["AP50"],
                          "bbox_AP": e["bbox"]["stats"]["AP"], "infer_ms": e["timing_ms"]["inference"]}
                      for m, e in pile["modes"].items()}
    result["pile_eval_min"] = (time.perf_counter() - t0) / 60
    with open(rpath, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ("train", "pile") if k in result}, indent=1))


if __name__ == "__main__":
    main()
