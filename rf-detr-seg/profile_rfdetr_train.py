"""Where one RF-DETR-Seg training step's time goes (rfdetr 1.12.1, PyTorch Lightning stack).

Runs rfdetr's own training (RFDETRSeg*.train) with an extra Lightning callback and timing wrappers, then stops:

  steps [0, warmup)                         warm-up, not counted
  steps [warmup, warmup+sync_steps)         synchronized breakdown: torch.cuda.synchronize() at every section edge, so
                                            each section's wall time includes its own GPU work (sum = step time;
                                            slower than real because CPU and GPU no longer overlap)
  next unsync_steps                         unsynchronized wall time per step (real it/s), data wait
  next prof_steps                           torch.profiler: CPU-side op time vs GPU kernel time, top kernels
  then one validation pass (limit_val_batches) timed: model forward (GPU, synchronized) vs the rest (CPU: post-
  processing, COCO evaluation)

Sections: data_wait (previous step end -> this step start: DataLoader next + host->device copy), backbone (DINOv2 +
projector), transformer (two-stage encoder proposals + decoder), seg_head (mask head over all layers), fwd_other
(heads, reshaping), matcher (all Hungarian calls), losses (criterion minus matcher), step_other (loss sum, logging),
backward, opt_ema (grad clip, optimizer step, zero_grad, EMA update, Lightning bookkeeping; per micro-batch, i.e.
optimizer cost / grad_accum).

  python profile_rfdetr_train.py --dataset /work/datasets/markers_crops720_v1 --out /work/sweep/profile/m_g13 \\
      --size medium --resolution 720 --batch 4 --grad-accum 4 --group-detr 13 --json /work/sweep/profile/m_g13.json
"""
import argparse
import json
import time
from collections import defaultdict

import torch
from pytorch_lightning import Callback

import rfdetr
import rfdetr.training as rft
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.training.module_model import RFDETRModelModule

SIZES = {"nano": rfdetr.RFDETRSegNano, "small": rfdetr.RFDETRSegSmall, "medium": rfdetr.RFDETRSegMedium,
         "large": rfdetr.RFDETRSegLarge}


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


class Timer:
    def __init__(self):
        self.sync = False
        self.on = False
        self.acc = defaultdict(float)
        self.count = defaultdict(int)
        self.open = {}

    def now(self):
        if self.sync:
            torch.cuda.synchronize()
        return time.perf_counter()

    def start(self, name):
        if self.on:
            self.open[name] = self.now()

    def stop(self, name):
        if self.on and name in self.open:
            self.acc[name] += self.now() - self.open.pop(name)
            self.count[name] += 1

    def wrap(self, name, fn):
        def wrapped(*a, **k):
            self.start(name)
            try:
                return fn(*a, **k)
            finally:
                self.stop(name)
        return wrapped

    def reset(self):
        self.acc.clear()
        self.count.clear()
        self.open.clear()


T = Timer()
_orig_match_many = HungarianMatcher._match_many
HungarianMatcher._match_many = T.wrap("matcher", _orig_match_many)  # batched fast path (declines for masks)
RFDETRModelModule._eval_forward = T.wrap("val_forward", RFDETRModelModule._eval_forward)  # EMA model in val
HungarianMatcher.forward = T.wrap("matcher", HungarianMatcher.forward)  # per-layer path; identity check still holds


class ProfileCallback(Callback):
    def __init__(self, a):
        self.a = a
        self.step = -1
        self.t_end = None
        self.walls = []
        self.data_waits = []
        self.result = {}
        self.prof = None
        self.min_avail = mem_available_gb()
        self.val_t0 = None

    # ---- setup: timing wrappers on the model's parts
    def on_train_start(self, trainer, pl_module):
        self.result["config"] = vars(self.a)
        self.result["accumulate_grad_batches"] = trainer.accumulate_grad_batches
        self.result["precision"] = str(trainer.precision)
        self.result["model_class"] = type(pl_module.model).__name__  # OptimizedModule when compile=True
        torch.cuda.reset_peak_memory_stats()
        if self.a.sync_steps == 0:  # speed probe: no timing hooks inside a (possibly compiled) model
            return
        m = pl_module.model
        for name, mod in (("model_fwd", m), ("backbone", m.backbone), ("transformer", m.transformer),
                          ("criterion", pl_module.criterion)):
            mod.register_forward_pre_hook(lambda *_x, n=name: T.start(n))
            mod.register_forward_hook(lambda *_x, n=name: T.stop(n))
        head = m.segmentation_head
        head.sparse_forward = T.wrap("seg_head", head.sparse_forward)
        head.forward = T.wrap("seg_head", head.forward)
        self.result["matcher_type"] = type(pl_module.criterion.matcher).__name__

    def _phase(self):
        a, s = self.a, self.step
        if s < a.warmup:
            return "warmup"
        if s < a.warmup + a.sync_steps:
            return "sync"
        if s < a.warmup + a.sync_steps + a.unsync_steps:
            return "unsync"
        if s < a.warmup + a.sync_steps + a.unsync_steps + a.prof_steps:
            return "prof"
        return "done"

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.step += 1
        ph = self._phase()
        if ph == "sync" and not T.sync:
            T.reset()
            T.sync = T.on = True
            self.sync_t0 = None
        if ph == "unsync" and T.sync:
            self.result["sync"] = self._summary_sync()
            T.sync = T.on = False
        if ph == "prof" and self.prof is None:
            torch.cuda.synchronize()
            self.prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self.prof.__enter__()
            self.prof_t0 = time.perf_counter()
        t = T.now() if T.sync else time.perf_counter()
        if self.t_end is not None:
            self.data_waits.append((ph, t - self.t_end))
        self.t_start = t
        T.start("step_total")

    def on_before_backward(self, trainer, pl_module, loss):
        T.start("backward")

    def on_after_backward(self, trainer, pl_module):
        T.stop("backward")
        T.start("opt_ema")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        T.stop("opt_ema")
        T.stop("step_total")
        ph = self._phase()
        t = T.now() if T.sync else time.perf_counter()
        self.walls.append((ph, t - self.t_start))
        self.t_end = t
        if self.step % 20 == 0:
            self.min_avail = min(self.min_avail, mem_available_gb())
        a = self.a
        if ph == "prof" and self.step == a.warmup + a.sync_steps + a.unsync_steps + a.prof_steps - 1:
            torch.cuda.synchronize()
            wall = time.perf_counter() - self.prof_t0
            self.prof.__exit__(None, None, None)
            self.result["profiler"] = self._summary_prof(wall)
            self.prof = None
        if self._phase_after() == "done":
            self.result["unsync"] = self._summary_unsync()
            self.result["memory"] = {"max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
                                     "max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
                                     "min_MemAvailable_gb": self.min_avail}
            trainer.should_stop = True  # Lightning then runs the validation pass (training_epoch_loop)
            T.reset()
            T.sync = T.on = True  # validation forward timed synchronized
            self.dump()

    def _phase_after(self):
        self.step += 1
        ph = self._phase()
        self.step -= 1
        return ph

    # ---- validation
    def on_validation_epoch_start(self, trainer, pl_module):
        if self.step < 0:
            return
        torch.cuda.synchronize()
        self.val_t0 = time.perf_counter()

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.val_t0 is None:
            return
        torch.cuda.synchronize()
        total = time.perf_counter() - self.val_t0
        fwd = T.acc.get("val_forward", 0.0)
        nb = trainer.num_val_batches[0] if trainer.num_val_batches else 0
        self.result["validation"] = {"batches": nb, "total_s_until_epoch_end_hook": total,
                                     "model_forward_s_sync": fwd, "rest_s": total - fwd,
                                     "note": "rest = postprocess + COCO accumulate/evaluate + Lightning; the "
                                             "COCOEvalCallback runs before this callback's epoch-end hook"}
        self.dump()

    def on_validation_end(self, trainer, pl_module):
        if self.val_t0 is not None:
            self.result["validation"]["total_s_incl_val_end"] = time.perf_counter() - self.val_t0
            self.dump()

    # ---- summaries
    def _summary_sync(self):
        n = self.a.sync_steps
        acc = {k: v / n * 1000 for k, v in T.acc.items()}
        fwd = acc.get("model_fwd", 0)
        crit = acc.get("criterion", 0)
        waits = [w for ph, w in self.data_waits if ph == "sync"]
        rows = {
            "data_wait": sum(waits) / max(1, len(waits)) * 1000,
            "backbone": acc.get("backbone", 0),
            "transformer": acc.get("transformer", 0),
            "seg_head": acc.get("seg_head", 0),
            "fwd_other": fwd - acc.get("backbone", 0) - acc.get("transformer", 0) - acc.get("seg_head", 0),
            "matcher": acc.get("matcher", 0),
            "losses": crit - acc.get("matcher", 0),
            "step_other": acc.get("step_total", 0) - fwd - crit - acc.get("backward", 0) - acc.get("opt_ema", 0),
            "backward": acc.get("backward", 0),
            "opt_ema": acc.get("opt_ema", 0),
        }
        rows["total"] = sum(rows.values())
        return {"ms_per_microbatch": rows, "raw_ms": acc}

    def _summary_unsync(self):
        walls = [w for ph, w in self.walls if ph == "unsync"]
        waits = [w for ph, w in self.data_waits if ph == "unsync"]
        step = sum(walls) / len(walls)
        wait = sum(waits) / max(1, len(waits))
        h = len(walls) // 2  # second half: compile warm-up / recompiles for new input sizes mostly done
        late = (sum(walls[h:]) + sum(waits[h:])) / max(1, len(walls) - h)
        return {"ms_step_compute": step * 1000, "ms_data_wait": wait * 1000, "steps": len(walls),
                "it_per_s": 1 / (step + wait), "img_per_s": self.a.batch / (step + wait),
                "img_per_s_second_half": self.a.batch / late}

    def _summary_prof(self, wall):
        ka = self.prof.key_averages()
        evts = list(ka)
        n = self.a.prof_steps

        def dev(e):
            return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
        # device-side events only (kernels, memcpy, memset): op-level and annotation rows would count kernels twice
        kern = [e for e in evts if str(getattr(e, "device_type", "")).endswith("CUDA") and dev(e) > 0
                and not e.key.startswith(("Optimizer.", "ProfilerStep"))]
        kernel_us = sum(dev(e) for e in kern)
        top_gpu = sorted(kern, key=dev, reverse=True)[:25]
        top_cpu = sorted(evts, key=lambda e: e.self_cpu_time_total, reverse=True)[:25]
        launches = sum(e.count for e in evts if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC",
                                                          "cuLaunchKernelEx"))
        return {"wall_ms_per_step": wall / n * 1000, "gpu_kernel_ms_per_step": kernel_us / n / 1000,
                "gpu_busy_fraction": kernel_us / 1e6 / wall, "kernel_launches_per_step": launches / n,
                "top_gpu": [(e.key[:90], dev(e) / n / 1000, e.count // n) for e in top_gpu],
                "top_cpu_self": [(e.key[:90], e.self_cpu_time_total / n / 1000, e.count // n) for e in top_cpu]}

    def dump(self):
        with open(self.a.json, "w") as f:
            json.dump(self.result, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--size", default="medium", choices=SIZES)
    ap.add_argument("--resolution", type=int, default=720)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--group-detr", type=int, default=13)
    ap.add_argument("--num-queries", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--multi-scale", default="per-batch", help="rfdetr multi_scale ('off' = fixed resolution)")
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--sync-steps", type=int, default=40)
    ap.add_argument("--unsync-steps", type=int, default=32)
    ap.add_argument("--prof-steps", type=int, default=8)
    ap.add_argument("--val-batches", type=float, default=1.0, help="limit_val_batches for the timed validation")
    ap.add_argument("--model-extra", default="{}", help="JSON dict of further rfdetr model kwargs (e.g. compile)")
    ap.add_argument("--train-extra", default="{}", help="JSON dict of further rfdetr train() kwargs")
    a = ap.parse_args()

    cb = ProfileCallback(a)
    orig_build = rft.build_trainer

    def build_trainer(tc, mc, **kw):
        kw["extra_callbacks"] = list(kw.get("extra_callbacks", ())) + [cb]
        kw["limit_val_batches"] = a.val_batches
        kw["num_sanity_val_steps"] = 0
        return orig_build(tc, mc, **kw)
    rft.build_trainer = build_trainer

    mk = {"group_detr": a.group_detr, "resolution": a.resolution, **json.loads(a.model_extra)}
    if a.num_queries:
        mk.update(num_queries=a.num_queries, num_select=a.num_queries)
    model = SIZES[a.size](**mk)
    model.train(dataset_dir=a.dataset, output_dir=a.out, epochs=1, batch_size=a.batch, grad_accum_steps=a.grad_accum,
                num_workers=a.workers, multi_scale=a.multi_scale, progress_bar=None, tensorboard=False,
                **json.loads(a.train_extra))
    cb.dump()
    print(json.dumps({k: v for k, v in cb.result.items() if k != "profiler"}, indent=1))


if __name__ == "__main__":
    main()
