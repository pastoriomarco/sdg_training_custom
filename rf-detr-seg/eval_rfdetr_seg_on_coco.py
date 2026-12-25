#!/usr/bin/env python3
"""COCO evaluation of an RF-DETR-Seg model on non-square images: stretch, letterbox, center crop and square tiles.

Every mode runs the same model on the same images; only the pre/post-processing of decode_rfdetr_seg.py changes:
  stretch          rfdetr's own predict(): whole image resized to the square input, aspect not kept
  letterbox        Isaac ROS encoder letterbox (aspect kept, centred, black bands); masks: content region of the
                   logit map cropped and resized to the original image in one step
  letterbox_isaac  same input; masks returned through the maintainer's Isaac ROS node chain (binary mask at network
                   resolution -> CropNode -> linear ResizeNode -> foreground > 0)
  center_crop      central square of the image (1280x720 -> columns 280..999) resized to the input: proportions
                   kept at full vertical resolution, outer columns not seen (parts there count as misses; compare
                   recall inside the crop separately before judging)
  tiles            overlapping square tiles of side = image height (1280x720: x 0..719 and 560..1279), each like
                   center_crop, decoded into the full frame and merged (decode_rfdetr_seg.decode_tiles: per-class
                   mask-IoU NMS across tiles, detections cut by a tile's inner edge yield to the other tile); both
                   tiles go through the model as one batch (ONNX with a static batch of 1: two runs) and the timing
                   counts both
  tiles_join       tiles with join_cut: two matched detections that are BOTH cut by a tile edge (a part longer
                   than the overlap) are joined into one (mask union) instead of keeping one piece; opt-in variant

  # trained checkpoint (PyTorch, GPU if available)
  python3 eval_rfdetr_seg_on_coco.py --coco-dir /data/markers_piles_v1 \\
      --checkpoint /work/runs/markers_v1_medium/checkpoint_best_ema.pth --size medium --out eval.json
  # ONNX export (ONNX Runtime, CPU)
  python3 eval_rfdetr_seg_on_coco.py --coco-dir DATASET --onnx rfdetr-seg-medium.onnx --max-images 50
  # self-check of the evaluation itself, no model: GT rendered into fake network outputs
  python3 eval_rfdetr_seg_on_coco.py --coco-dir DATASET --oracle 432 --max-images 20

Reports COCO segm and bbox AP (pycocotools), per-class AP, COCO recall at IoU 0.5 (maxDets 100), instance
recall/precision at IoU 0.5 for detections above --deploy-threshold, and mean per-image timing.
Model label k is mapped to a dataset category BY NAME (label names from the checkpoint / ONNX metadata, or
--class-names); the run stops if a model class has no category of that name.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_rfdetr_seg import (IMAGENET_MEAN, IMAGENET_STD, OnnxRunner, Placement, decode,  # noqa: E402
                               decode_tiles, isaac_letterbox_rect, load_rgb, preprocess, preprocess_tiles)

MODES = {  # mode -> (image fit, mask_mapping)
    "stretch": ("stretch", "direct"),
    "letterbox": ("letterbox", "direct"),
    "letterbox_isaac": ("letterbox", "isaac"),
    "center_crop": ("center_crop", "direct"),
    "tiles": ("tiles", "direct"),
    "tiles_join": ("tiles", "direct"),  # tiles + join_cut: pieces cut in both tiles joined (opt-in variant)
}


# --------------------------------------------------------------------------------------------------------------------
# Model runners: (B, 3, H, W) float32 -> raw (dets, labels, masks) numpy arrays with batch B (tiles: B = 2).
# --------------------------------------------------------------------------------------------------------------------
class TorchRunner:
    def __init__(self, checkpoint: str, size: str, device: str | None, threads: int, trust_checkpoint: bool):
        import rfdetr
        import torch

        torch.set_num_threads(threads)
        cls = {"nano": rfdetr.RFDETRSegNano, "small": rfdetr.RFDETRSegSmall, "medium": rfdetr.RFDETRSegMedium,
               "large": rfdetr.RFDETRSegLarge}[size]
        kwargs = {"device": device} if device else {}
        self.model = cls.from_checkpoint(checkpoint, trust_checkpoint=trust_checkpoint, **kwargs)
        self.torch = torch
        self.device = torch.device(device) if device else torch.device(self.model.model.device)
        self.inner = self.model.model.model.to(self.device).eval()
        self.net_h = self.net_w = int(self.model.model_config.resolution)
        self.mean, self.std = tuple(self.model.means), tuple(self.model.stds)
        self.num_select = int(self.model.model.postprocess.num_select)
        self.class_names = list(self.model.class_names)
        self.desc = f"checkpoint {checkpoint} ({size}, {self.device}, resolution {self.net_h})"

    def __call__(self, nchw: np.ndarray):
        with self.torch.inference_mode():
            out = self.inner(self.torch.from_numpy(nchw).to(self.device))
            res = tuple(out[k].float().cpu().numpy() for k in ("pred_boxes", "pred_logits", "pred_masks"))
        return res

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)


class OnnxModel:
    def __init__(self, onnx_path: str, threads: int):
        self.runner = OnnxRunner(onnx_path, threads)
        self.net_h, self.net_w = int(self.runner.net_h), int(self.runner.net_w)
        meta = self.runner.meta
        self.mean = tuple(meta.get("means", IMAGENET_MEAN))
        self.std = tuple(meta.get("stds", IMAGENET_STD))
        self.num_select = meta.get("num_select")
        names = {int(k): v for k, v in meta.get("class_id_to_name", {}).items()}
        self.class_names = [names[i] for i in range(len(names))] if names else []
        self.desc = f"onnx {onnx_path} (ONNX Runtime CPU, input {self.net_h}x{self.net_w})"

    def __call__(self, nchw: np.ndarray):
        raw = self.runner(nchw)
        return raw["dets"], raw["labels"], raw["masks"]

    def sync(self):
        pass


class OracleModel:
    """No model: renders the ground truth into raw outputs of a network with the given input size (mask grid /4).

    Checks the evaluation and the geometry end to end; the segm AP it reaches is the ceiling the mask grid allows
    in each mode (the letterbox leaves fewer grid rows for the image content)."""

    def __init__(self, resolution: int, class_names: list[str]):
        self.net_h = self.net_w = resolution
        self.mean, self.std = IMAGENET_MEAN, IMAGENET_STD
        self.num_select = None
        self.class_names = class_names
        self.desc = f"oracle (ground truth rendered at {resolution}x{resolution}, mask grid /4)"
        self.anns, self.places, self.src_hw = [], [Placement()], (0, 0)

    def set_image(self, anns, places: list[Placement], src_hw, label_of_cat):
        """places: one Placement per batch entry (one tile each for mode tiles)."""
        self.anns, self.places, self.src_hw, self.label_of_cat = anns, places, src_hw, label_of_cat

    def __call__(self, nchw):
        from pycocotools import mask as mask_utils

        src_h, src_w = self.src_hw
        gts = []
        for a in self.anns:
            seg = a["segmentation"]
            rle = mask_utils.frPyObjects(seg, src_h, src_w) if isinstance(seg["counts"], list) else seg
            gts.append(mask_utils.decode(rle).astype(np.float32))
        outs = [self._render(p, gts) for p in self.places]
        return tuple(np.stack([o[k] for o in outs]) for k in range(3))

    def _render(self, p: Placement, gts):
        """Ground truth as one network's raw outputs. With a crop, the network sees only the crop: parts outside it
        get no confident query, a part cut by it gets the box of its visible piece."""
        src_h, src_w = self.src_hw
        sx0, sy0, sw, sh = p.crop if p.crop is not None else (0, 0, src_w, src_h)
        n, net = max(1, len(self.anns)), self.net_h
        ox, oy, cw, ch = p.pixel_rect(net, net)
        rows = np.arange(net)
        cols = np.arange(net)
        r_in = (rows >= oy) & (rows < oy + ch)
        c_in = (cols >= ox) & (cols < ox + cw)
        r_src = np.clip(sy0 + np.floor((rows + 0.5 - oy) / ch * sh), 0, src_h - 1).astype(int)  # nearest pixel
        c_src = np.clip(sx0 + np.floor((cols + 0.5 - ox) / cw * sw), 0, src_w - 1).astype(int)
        dets = np.tile(np.float32([0.5, 0.5, 0.01, 0.01]), (n, 1))
        labels = np.full((n, len(self.class_names) + 1), -20.0, np.float32)
        masks = np.full((n, net // 4, net // 4), -10.0, np.float32)
        for i, (a, gt) in enumerate(zip(self.anns, gts)):
            if p.crop is None:
                x, y, w, h = a["bbox"]
            else:
                vis = gt[sy0:sy0 + sh, sx0:sx0 + sw] > 0
                if not vis.any():
                    continue
                rr, cc = np.flatnonzero(vis.any(1)), np.flatnonzero(vis.any(0))
                x, y, w, h = cc[0], rr[0], cc[-1] + 1 - cc[0], rr[-1] + 1 - rr[0]  # crop pixels
            nx1, nx2 = p.x0 + x / sw * p.w, p.x0 + (x + w) / sw * p.w
            ny1, ny2 = p.y0 + y / sh * p.h, p.y0 + (y + h) / sh * p.h
            dets[i] = [(nx1 + nx2) / 2, (ny1 + ny2) / 2, nx2 - nx1, ny2 - ny1]
            labels[i, self.label_of_cat[a["category_id"]]] = 10.0
            net_mask = gt[r_src][:, c_src] * r_in[:, None] * c_in[None, :]
            frac = net_mask.reshape(net // 4, 4, net // 4, 4).mean(axis=(1, 3))
            masks[i] = (frac - 0.5) * 20.0
        return dets, labels, masks

    def sync(self):
        pass


# --------------------------------------------------------------------------------------------------------------------
# Dataset + class mapping.
# --------------------------------------------------------------------------------------------------------------------
def find_annotations(coco_dir: str) -> str:
    for pattern in ("coco_annotations_*.json", os.path.join("coco", "coco_annotations_*.json"),
                    "_annotations.coco.json"):
        hits = sorted(glob.glob(os.path.join(coco_dir, pattern)))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            sys.exit(f"several annotation files in {coco_dir}: {hits}; pass --annotations")
    sys.exit(f"no coco_annotations_*.json in {coco_dir} or {coco_dir}/coco; pass --annotations")


def label_to_category(class_names: list[str], categories: list[dict]) -> dict[int, int]:
    by_name = {c["name"]: c["id"] for c in categories}
    missing = [n for n in class_names if n not in by_name]
    if missing or not class_names:
        sys.exit(f"model classes without a dataset category of the same name: {missing or 'no class names'}; "
                 f"dataset has {sorted(by_name)}")
    return {k: by_name[n] for k, n in enumerate(class_names)}


# --------------------------------------------------------------------------------------------------------------------
# Metrics.
# --------------------------------------------------------------------------------------------------------------------
STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small",
              "AR_medium", "AR_large"]


def class_agnostic(gt, results_by_mode: dict) -> None:
    """Merge all categories into one ("object", id 1), in the ground truth and in every result list, in place: scores
    instance masks regardless of class (comparison with class-agnostic models such as SAM)."""
    gt.dataset["categories"] = [{"id": 1, "name": "object", "supercategory": "object"}]
    for a in gt.dataset["annotations"]:
        a["category_id"] = 1
    gt.createIndex()
    for per_type in results_by_mode.values():
        for rs in per_type.values():
            for r in rs:
                r["category_id"] = 1


def crop_region_coco(gt, img_ids):
    """GT restricted to annotations whose box centre lies inside each image's central square (center_crop's field of
    view), and a predicate keeping predictions whose box centre lies inside it too. Lets every mode be compared on the
    region center_crop can see."""
    from pycocotools.coco import COCO

    rect = {i: Placement.center_crop(gt.imgs[i]["width"], gt.imgs[i]["height"]).crop for i in img_ids}

    def inside(img_id, bbox):
        x0, y0, w, h = rect[img_id]
        cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
        return x0 <= cx < x0 + w and y0 <= cy < y0 + h

    ds = dict(gt.dataset)
    ds["annotations"] = [a for a in gt.dataset["annotations"] if a["image_id"] in rect and inside(a["image_id"], a["bbox"])]
    sub = COCO()
    sub.dataset = ds
    sub.createIndex()

    def keep(r):
        if "bbox" in r:
            return inside(r["image_id"], r["bbox"])
        from pycocotools import mask as mu
        return inside(r["image_id"], list(mu.toBbox(r["segmentation"])))

    return sub, keep


def coco_metrics(gt, results: list[dict], iou_type: str, img_ids: list[int]) -> dict:
    from pycocotools.cocoeval import COCOeval

    if not results:
        return {"stats": dict.fromkeys(STAT_NAMES, 0.0), "per_class": {}, "recall50": 0.0}
    dt = gt.loadRes(results)
    ev = COCOeval(gt, dt, iou_type)
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    print(f"--- {iou_type}")
    ev.summarize()
    prec = ev.eval["precision"]  # [T, R, K, A, M]; A=0 all areas, M=-1 maxDets 100
    rec = ev.eval["recall"]  # [T, K, A, M]
    per_class = {}
    for k, cat_id in enumerate(ev.params.catIds):
        p_all, p50, r50 = prec[:, :, k, 0, -1], prec[0, :, k, 0, -1], rec[0, k, 0, -1]
        if r50 < 0:  # no ground truth of this class in the evaluated images
            continue
        per_class[gt.cats[cat_id]["name"]] = {
            "AP": float(p_all[p_all > -1].mean()) if (p_all > -1).any() else 0.0,
            "AP50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else 0.0,
            "recall50": float(r50)}
    r = rec[0, :, 0, -1]
    return {"stats": {n: float(v) for n, v in zip(STAT_NAMES, ev.stats)}, "per_class": per_class,
            "recall50": float(r[r > -1].mean()) if (r > -1).any() else 0.0}


def instance_recall(gt, results: list[dict], iou_type: str, img_ids: list[int], threshold: float) -> dict:
    """Greedy COCO-style matching (by score, same class, IoU >= 0.5) of the detections with score > threshold."""
    from pycocotools import mask as mask_utils

    by_img: dict[int, list[dict]] = {}
    for r in results:
        if r["score"] > threshold:
            by_img.setdefault(r["image_id"], []).append(r)
    tp = n_gt = n_dt = 0
    for img_id in img_ids:
        gts = [a for a in gt.imgToAnns[img_id] if not a.get("iscrowd", 0)]
        dts = by_img.get(img_id, [])
        n_gt, n_dt = n_gt + len(gts), n_dt + len(dts)
        for cat in {a["category_id"] for a in gts}:
            g = [a for a in gts if a["category_id"] == cat]
            d = sorted((r for r in dts if r["category_id"] == cat), key=lambda r: -r["score"])
            if not d:
                continue
            if iou_type == "segm":
                gobj, dobj = [gt.annToRLE(a) for a in g], [r["segmentation"] for r in d]
            else:
                gobj, dobj = [a["bbox"] for a in g], [r["bbox"] for r in d]
            iou = np.asarray(mask_utils.iou(dobj, gobj, [0] * len(g))).reshape(len(d), len(g))
            used = np.zeros(len(g), bool)
            for row in iou:
                row = np.where(used, -1.0, row)
                j = int(np.argmax(row))
                if row[j] >= 0.5:
                    used[j] = True
                    tp += 1
    return {"threshold": threshold, "recall": tp / max(n_gt, 1), "precision": tp / max(n_dt, 1),
            "tp": tp, "gt": n_gt, "detections": n_dt}


# --------------------------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco-dir", required=True, help="dataset folder (or its coco/ subfolder); image paths in the "
                    "annotation file are relative to the folder holding it")
    ap.add_argument("--annotations", help="annotation JSON (default: the single coco_annotations_*.json found)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="rfdetr training checkpoint (.pth), loaded with from_checkpoint")
    src.add_argument("--onnx", help="rfdetr ONNX export (static shape)")
    src.add_argument("--oracle", type=int, metavar="RES", help="no model: ground truth rendered at RES x RES")
    ap.add_argument("--size", default="medium", choices=["nano", "small", "medium", "large"])
    ap.add_argument("--device", help="torch device for --checkpoint (default: rfdetr's choice, cuda if available)")
    ap.add_argument("--trust-checkpoint", action="store_true", help="allow full-pickle checkpoint loading")
    ap.add_argument("--inside-crop", action="store_true",
                    help="also score every mode only on parts whose centre lies in the central square (center_crop field of view)")
    ap.add_argument("--modes", nargs="+", default=["stretch", "letterbox"], choices=list(MODES))
    ap.add_argument("--max-images", type=int, default=0, help="evaluate only the first N images (0 = all)")
    ap.add_argument("--score-threshold", type=float, default=0.01,
                    help="detections kept for COCO AP: score > this, at most --max-dets per image")
    ap.add_argument("--max-dets", type=int, default=100)
    ap.add_argument("--deploy-threshold", type=float, default=0.5,
                    help="score threshold for the instance recall/precision report (rfdetr predict() default)")
    ap.add_argument("--pil-resize", action="store_true", help="resize like rfdetr training (PIL, antialiased)")
    ap.add_argument("--tile-iou", type=float, default=0.5, help="mode tiles: mask-IoU threshold of the tile merge")
    ap.add_argument("--tile-join-cut", action="store_true",
                    help="mode tiles: join two matched pieces when both are cut by a tile edge (opt-in)")
    ap.add_argument("--class-names", help="text file, one class name per line in model label order "
                    "(overrides the names stored in the checkpoint / ONNX)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--class-agnostic", action="store_true",
                    help="score with all classes merged into one (GT and detections; per-class tables then empty)")
    ap.add_argument("--out", help="write all metrics as JSON here")
    args = ap.parse_args()

    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO

    ann_path = args.annotations or find_annotations(args.coco_dir)
    img_root = os.path.dirname(os.path.abspath(ann_path))
    with open(ann_path) as f:
        dataset = json.load(f)
    if any(a["id"] == 0 for a in dataset["annotations"]):
        # pycocotools' COCOeval stores the matched GT id in dtMatches and treats 0 as "unmatched", so an annotation
        # with id 0 (Replicator's CocoMaskWriter starts at 0) turns a correct detection into a false positive.
        for a in dataset["annotations"]:
            a["id"] += 1
        print("annotation ids start at 0: shifted by +1 for COCOeval")
    gt = COCO()
    gt.dataset = dataset
    gt.createIndex()
    categories = gt.loadCats(gt.getCatIds())

    if args.checkpoint:
        model = TorchRunner(args.checkpoint, args.size, args.device, args.threads, args.trust_checkpoint)
    elif args.onnx:
        model = OnnxModel(args.onnx, args.threads)
    else:  # rfdetr's label order for a remapped COCO dataset: categories sorted by id
        model = OracleModel(args.oracle, [c["name"] for c in sorted(categories, key=lambda c: c["id"])])
    if args.class_names:
        model.class_names = [ln.strip() for ln in open(args.class_names) if ln.strip()]
    cat_of_label = label_to_category(model.class_names, categories)
    print(f"model: {model.desc}")
    print("label -> category: " + ", ".join(f"{k}:{n}->{cat_of_label[k]}" for k, n in enumerate(model.class_names)))

    img_ids = sorted(gt.getImgIds())
    if args.max_images:
        img_ids = img_ids[:args.max_images]
    sizes = {(gt.imgs[i]["width"], gt.imgs[i]["height"]) for i in img_ids}
    print(f"{len(img_ids)} images, sizes {sorted(sizes)}, {sum(len(gt.imgToAnns[i]) for i in img_ids)} annotations; "
          f"modes {args.modes}")
    for w, h in sorted(sizes):
        print(f"  {w}x{h} -> {model.net_w}x{model.net_h}: letterbox content rect (x, y, w, h) = "
              f"{isaac_letterbox_rect(w, h, model.net_w, model.net_h)}")

    num_select = min(model.num_select or args.max_dets, args.max_dets)
    results = {m: {"segm": [], "bbox": []} for m in args.modes}
    timing = {m: {"preprocess": [], "inference": [], "decode": []} for m in args.modes}
    t_start = time.perf_counter()
    for n, img_id in enumerate(img_ids):
        info = gt.imgs[img_id]
        src_hw = (info["height"], info["width"])
        rgb = None if args.oracle else load_rgb(os.path.join(img_root, info["file_name"]))
        if rgb is not None and rgb.shape[:2] != src_hw:
            sys.exit(f"{info['file_name']}: image is {rgb.shape[1]}x{rgb.shape[0]}, annotation says "
                     f"{info['width']}x{info['height']}")
        for mode in args.modes:
            fit, mapping = MODES[mode]
            letterbox, center_crop = fit == "letterbox", fit == "center_crop"
            t0 = time.perf_counter()
            if rgb is None:
                nchw = None
                if fit == "tiles":
                    places = Placement.tiles(src_hw[1], src_hw[0])
                elif center_crop:
                    places = [Placement.center_crop(src_hw[1], src_hw[0])]
                elif letterbox:
                    places = [Placement.letterbox(src_hw[1], src_hw[0], model.net_w, model.net_h)]
                else:
                    places = [Placement()]
                model.set_image(gt.imgToAnns[img_id], places, src_hw, {c: k for k, c in cat_of_label.items()})
            elif fit == "tiles":
                nchw, places = preprocess_tiles(rgb, model.net_h, model.net_w, mean=model.mean, std=model.std,
                                                pil_resize=args.pil_resize)
            else:
                nchw, place = preprocess(rgb, model.net_h, model.net_w, letterbox=letterbox, mean=model.mean,
                                         std=model.std, pil_resize=args.pil_resize, center_crop=center_crop)
                places = [place]
            t1 = time.perf_counter()
            if n == 0 and args.checkpoint:  # warm-up (CUDA context, cudnn autotune) outside the timing
                model(nchw)
                model.sync()
                t1 = time.perf_counter()
            dets, labels, masks = model(nchw)
            model.sync()
            t2 = time.perf_counter()
            if n == 0 and labels.shape[-1] != len(model.class_names) + 1:
                sys.exit(f"model has {labels.shape[-1]} label slots, expected {len(model.class_names)} classes + "
                         "no-object; check --class-names / the checkpoint's class names")
            excl = tuple(range(len(model.class_names), labels.shape[-1]))  # unnamed slots: the no-object slot
            if fit == "tiles":
                inst = decode_tiles(dets, labels, masks, src_hw, places, threshold=args.score_threshold,
                                    num_select=num_select, exclude_class_ids=excl, mask_mapping=mapping,
                                    net_hw=(model.net_h, model.net_w), iou_threshold=args.tile_iou,
                                    max_dets=args.max_dets, join_cut=args.tile_join_cut or mode == "tiles_join")
            else:
                inst = decode(dets, labels, masks, src_hw, threshold=args.score_threshold, num_select=num_select,
                              placement=places[0], exclude_class_ids=excl, mask_mapping=mapping,
                              net_hw=(model.net_h, model.net_w))
            t3 = time.perf_counter()
            for i in range(len(inst.scores)):
                cat = cat_of_label[int(inst.class_ids[i])]
                score = float(inst.scores[i])
                x1, y1, x2, y2 = (float(v) for v in inst.boxes_xyxy[i])
                rle = mask_utils.encode(np.asfortranarray(inst.masks[i] > 0))
                rle["counts"] = rle["counts"].decode("ascii")
                results[mode]["segm"].append({"image_id": img_id, "category_id": cat, "score": score,
                                              "segmentation": rle})
                results[mode]["bbox"].append({"image_id": img_id, "category_id": cat, "score": score,
                                              "bbox": [x1, y1, x2 - x1, y2 - y1]})
            for key, dt in (("preprocess", t1 - t0), ("inference", t2 - t1), ("decode", t3 - t2)):
                timing[mode][key].append(dt * 1000.0)
        if (n + 1) % 50 == 0 or n + 1 == len(img_ids):
            print(f"  {n + 1}/{len(img_ids)} images, {time.perf_counter() - t_start:.0f} s", flush=True)

    report = {"model": model.desc, "annotations": ann_path, "images": len(img_ids), "score_threshold":
              args.score_threshold, "max_dets": args.max_dets, "pil_resize": args.pil_resize,
              "tile_iou": args.tile_iou, "tile_join_cut": args.tile_join_cut,
              "label_to_category": {model.class_names[k]: c for k, c in cat_of_label.items()}, "modes": {},
              "class_agnostic": args.class_agnostic}
    if args.class_agnostic:
        class_agnostic(gt, results)
    for mode in args.modes:
        print(f"\n===== {mode}")
        entry = {"timing_ms": {k: float(np.mean(v)) for k, v in timing[mode].items()}}
        for iou_type in ("segm", "bbox"):
            entry[iou_type] = coco_metrics(gt, results[mode][iou_type], iou_type, img_ids)
            entry[iou_type]["at_deploy_threshold"] = instance_recall(gt, results[mode][iou_type], iou_type, img_ids,
                                                                     args.deploy_threshold)
        if args.inside_crop:  # same model, scored only on parts whose box centre lies in the central square
            gt_in, keep_img = crop_region_coco(gt, img_ids)
            entry["inside_crop"] = {}
            for iou_type in ("segm", "bbox"):
                # pycocotools' loadRes adds bbox/area/id (numpy) to the dicts in place: rebuild clean copies
                field = "segmentation" if iou_type == "segm" else "bbox"
                clean = [{"image_id": r["image_id"], "category_id": r["category_id"], "score": r["score"],
                          field: (list(map(float, r[field])) if field == "bbox" else r[field])}
                         for r in results[mode][iou_type]]
                res_in = [r for r in clean if keep_img(r)]
                entry["inside_crop"][iou_type] = coco_metrics(gt_in, res_in, iou_type, img_ids)
            first = STAT_NAMES[0]
            print(f"  inside the central square: segm {first} {entry['inside_crop']['segm']['stats'][first]:.4f}, "
                  f"bbox {first} {entry['inside_crop']['bbox']['stats'][first]:.4f}, "
                  f"segm recall50 {entry['inside_crop']['segm']['recall50']:.4f}")
        report["modes"][mode] = entry

    # Summary tables.
    modes = args.modes
    print("\n===== summary (" + model.desc + f", {len(img_ids)} images)")
    head = f"{'metric':<34s}" + "".join(f"{m:>17s}" for m in modes)
    print(head)
    for iou_type in ("segm", "bbox"):
        for key in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100"):
            print(f"{iou_type + ' ' + key:<34s}" + "".join(
                f"{report['modes'][m][iou_type]['stats'][key]:17.4f}" for m in modes))
        print(f"{iou_type + ' recall@IoU0.5 (COCO, 100 dets)':<34s}" + "".join(
            f"{report['modes'][m][iou_type]['recall50']:17.4f}" for m in modes))
        thr = args.deploy_threshold
        print(f"{iou_type + f' recall@0.5, score>{thr:g}':<34s}" + "".join(
            f"{report['modes'][m][iou_type]['at_deploy_threshold']['recall']:17.4f}" for m in modes))
        print(f"{iou_type + f' precision@0.5, score>{thr:g}':<34s}" + "".join(
            f"{report['modes'][m][iou_type]['at_deploy_threshold']['precision']:17.4f}" for m in modes))
    for key in ("preprocess", "inference", "decode"):
        print(f"{'mean ' + key + ' ms/image':<34s}" + "".join(
            f"{report['modes'][m]['timing_ms'][key]:17.1f}" for m in modes))
    print("\nper-class AP (segm | bbox), IoU 0.50:0.95")
    print(f"{'class':<22s}" + "".join(f"{m:>26s}" for m in modes))
    names = sorted({c for m in modes for c in report["modes"][m]["segm"]["per_class"]},
                   key=lambda c: gt.getCatIds(catNms=[c])[0])
    for c in names:
        row = f"{c:<22s}"
        for m in modes:
            s = report["modes"][m]["segm"]["per_class"].get(c, {}).get("AP", float("nan"))
            b = report["modes"][m]["bbox"]["per_class"].get(c, {}).get("AP", float("nan"))
            row += f"{s:16.4f} | {b:7.4f}"
        print(row)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
