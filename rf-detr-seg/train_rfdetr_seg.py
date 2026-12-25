"""Train RF-DETR-Seg on a Roboflow-layout COCO dataset and export ONNX.

  python train_rfdetr_seg.py --dataset /data/rfdetr --out /out [--size small] [--epochs 40] [--batch 8]
      [--parallel-matcher 8] [--group-detr 13] [--resolution 720]

--resolution N sets the square network input (default per size: Nano 312, Small 384, Medium 432, Large 504). rfdetr
requires N divisible by patch_size * num_windows (24 for every Seg size); the DINOv2 positional-embedding grid becomes
N // patch_size and the pretrained embeddings are bicubic-interpolated to it on load (rfdetr config.py
_sync_pe_with_resolution, models/weights.py interpolate_position_embeddings). The export then has input N x N and
masks N/4 x N/4.
"""
import argparse

import rfdetr

SIZES = {"nano": rfdetr.RFDETRSegNano, "small": rfdetr.RFDETRSegSmall, "medium": rfdetr.RFDETRSegMedium,
         "large": rfdetr.RFDETRSegLarge}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="small", choices=SIZES)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parallel-matcher", type=int, default=0, metavar="N_THREADS",
                    help="solve the Hungarian matching with SciPy in N threads (fast_matcher.py); 0 = rfdetr's own solver")
    ap.add_argument("--group-detr", type=int, default=None,
                    help="query groups while training (rfdetr default 13, at most 13 with the pretrained weights); "
                         "changes training dynamics")
    ap.add_argument("--resolution", type=int, default=None,
                    help="square input size, a multiple of 24 (e.g. 432, 648, 720 = a native 720x720 tile)")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="keep the pretrained DINOv2 encoder fixed; train only projector, decoder and heads")
    ap.add_argument("--export-only", action="store_true", help="export ONNX from the best checkpoint in --out")
    a = ap.parse_args()
    if a.parallel_matcher > 0:
        import fast_matcher

        fast_matcher.install(a.parallel_matcher)
    model_kwargs = {} if a.group_detr is None else {"group_detr": a.group_detr}
    if a.resolution is not None:
        if a.resolution <= 0 or a.resolution % 24:
            ap.error(f"--resolution {a.resolution}: must be a positive multiple of 24 (patch 12 x 2 windows)")
        model_kwargs["resolution"] = a.resolution
    if a.freeze_encoder:
        model_kwargs["freeze_encoder"] = True
    if a.export_only:
        model = SIZES[a.size].from_checkpoint(f"{a.out}/checkpoint_best_total.pth")
    else:
        model = SIZES[a.size](**model_kwargs)
        model.train(dataset_dir=a.dataset, output_dir=a.out, epochs=a.epochs, batch_size=a.batch,
                    grad_accum_steps=a.grad_accum, lr=a.lr, num_workers=a.workers, early_stopping=True, progress_bar="tqdm")
    model.export(output_dir=a.out)


if __name__ == "__main__":
    main()
