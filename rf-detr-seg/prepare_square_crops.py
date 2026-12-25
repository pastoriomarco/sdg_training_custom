#!/usr/bin/env python3
"""Build an RF-DETR Roboflow dataset (train/valid/test with _annotations.coco.json) of SQUARE crops from SDG outputs.

rfdetr 1.12.1 trains on square inputs only; a 1280x720 camera image stretched to the square squeezes every part by
1.78x. Training on square crops (side = image height) and inferring on overlapping square tiles
(decode_rfdetr_seg.py, fit "tiles") shows the network every part at its true proportions over the full field of view.

  python3 prepare_square_crops.py OUT --source SPEC [--source SPEC ...]
      [--crop-train random:2] [--crop-valid center] [--crop-test tiles] [--min-area 16] [--min-visible 0.25]
      [--seed 0] [--format png|jpg] [--workers 4] [--categories classes_unique.txt] [--size 0|432|648|720]
      [--smaller upscale|skip] [--limit N]

SPEC = PATH[,key=value...]. PATH is an SDG (Replicator COCO) root, either
  multi-split: PATH/{train,val,test}/coco_annotations_*.json (+ images relative to that file), mapped to
               train/valid/test; or
  single-split: PATH/coco_annotations_*.json or PATH/coco/coco_annotations_*.json, all images to `to` (default train).
Keys:
  to=train|valid|test  single-split sources: the split its images go to (default train)
  only=train+val       multi-split sources: use only these of its splits (default all)
  valid=F, test=F      move a fraction F of the frame GROUPS that would go to train to valid / test
  group=N              frames per group (SDG bin piles: --pile_views, 4): frame k belongs to group k // N, and a group
                       is never split across train/valid/test (views of one pile never leak). Default 1. The frame
                       index is the number in the Replicator file name (rgb_..._xxxx.0123.png), else the image id.
  weight=W             train split only: W x as many images (0.5 = a seeded random half, 2 = every image twice; random
                       crops of a repeated image differ). Default 1.
  crop=MODE            override the split's crop mode for this source

Crop modes (per split, --crop-<split>; side = min(height, width) of the image):
  none       the whole image (current prepare_rfdetr_dataset.py behaviour)
  center     the central square
  random:N   N distinct random squares per image (seeded; a square image has only one: the whole image)
  tiles      the inference tiles of decode_rfdetr_seg.tile_rects (1280x720: x 0 and 560)
--size N resizes every crop to N x N (PIL bilinear for pixels; masks bilinear on 0/255, foreground >= 128). A crop
whose side already is N keeps its native pixels (1280x720 crops at --size 720: no resampling at all); without --size
every crop keeps its native side. Images whose short side is below N (the 640x640 floating set at 720) are
upscaled, or skipped with --smaller skip. rfdetr's training pipeline still resizes (multi-scale) on load, so --size
mainly fixes the resampling method and the disk/decode cost.
Per crop and instance: the RLE mask is decoded (pycocotools), cropped, re-encoded (compressed RLE); bbox and area are
recomputed from the cropped mask. An instance is dropped when its remaining area is < --min-area source pixels or
< --min-visible of its area in the uncropped image (both before --size). Categories are matched BY NAME across
sources and renumbered 1..K (order: --categories file, else first appearance); image and annotation ids are unique
over the whole output and start at 1. Crop pixels are written as new PNG (or JPEG, --format jpg); an uncropped,
unresized image whose output format is its own is hard-linked (copied across file systems). A report (counts per
split and source) goes to stdout and to OUT/prepare_report.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_rfdetr_seg import tile_rects  # noqa: E402

OUT_SPLITS = ("train", "valid", "test")
NATIVE_SPLITS = {"train": "train", "val": "valid", "valid": "valid", "test": "test"}
FRAME_RE = re.compile(r"\.(\d+)\.[A-Za-z]+$")


# --------------------------------------------------------------------------------------------------------------------
# Geometry and masks (pure NumPy + pycocotools).
# --------------------------------------------------------------------------------------------------------------------
def parse_crop_mode(mode: str) -> tuple[str, int]:
    if mode in ("none", "center", "tiles"):
        return mode, 1
    m = re.fullmatch(r"random:(\d+)", mode)
    if m and int(m.group(1)) >= 1:
        return "random", int(m.group(1))
    raise ValueError(f"crop mode {mode!r}: expected none, center, random:N (N >= 1) or tiles")


def crop_rects(mode: str, width: int, height: int, rng: np.random.Generator | None = None
               ) -> list[tuple[int, int, int, int]]:
    """(x0, y0, w, h) crop rectangles of one image for a crop mode; duplicates removed (order kept)."""
    kind, n = parse_crop_mode(mode)
    side = min(width, height)
    if kind == "none":
        rects = [(0, 0, width, height)]
    elif kind == "center":
        rects = [((width - side) // 2, (height - side) // 2, side, side)]
    elif kind == "tiles":
        rects = tile_rects(width, height)
    else:
        rng = rng if rng is not None else np.random.default_rng()
        span = max(width, height) - side + 1  # crop positions along the long axis
        starts = sorted(int(v) for v in rng.choice(span, size=min(n, span), replace=False))  # N distinct squares
        rects = [(s, 0, side, side) if width >= height else (0, s, side, side) for s in starts]
    return list(dict.fromkeys(rects))


def decode_segmentation(seg, height: int, width: int) -> np.ndarray:
    """COCO segmentation (uncompressed / compressed RLE or polygons) -> (H, W) uint8 0/1."""
    from pycocotools import mask as mask_utils

    if isinstance(seg, dict):
        rle = mask_utils.frPyObjects(seg, height, width) if isinstance(seg["counts"], list) else seg
    else:
        rle = mask_utils.merge(mask_utils.frPyObjects(seg, height, width))
    return mask_utils.decode(rle)


def encode_mask(mask: np.ndarray) -> dict:
    """(H, W) bool/uint8 -> compressed RLE {"size": [H, W], "counts": str} (what rfdetr and COCOeval read)."""
    from pycocotools import mask as mask_utils

    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def mask_bbox(mask: np.ndarray) -> list[float]:
    """Tight [x, y, w, h] of a non-empty mask (COCO convention, pixel edges)."""
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return [float(cols[0]), float(rows[0]), float(cols[-1] + 1 - cols[0]), float(rows[-1] + 1 - rows[0])]


@dataclass
class DropStats:
    kept: int = 0
    dropped_area: int = 0  # remaining area < min_area
    dropped_visible: int = 0  # remaining area < min_visible * original area (but >= min_area)

    def add(self, o: "DropStats"):
        self.kept += o.kept
        self.dropped_area += o.dropped_area
        self.dropped_visible += o.dropped_visible


def crop_instances(masks: list[np.ndarray], rect: tuple[int, int, int, int], min_area: float, min_visible: float
                   ) -> tuple[list[tuple[int, np.ndarray]], DropStats]:
    """Crop full-image instance masks to rect; returns [(instance index, cropped mask)] of the kept ones + stats.

    Instances not in the crop at all are neither kept nor counted as dropped."""
    x0, y0, w, h = rect
    kept, st = [], DropStats()
    for i, m in enumerate(masks):
        full = int(np.count_nonzero(m))
        if full == 0:
            continue
        c = m[y0:y0 + h, x0:x0 + w]
        area = int(np.count_nonzero(c))
        if area == 0:
            continue
        if area < min_area:
            st.dropped_area += 1
        elif area < min_visible * full:
            st.dropped_visible += 1
        else:
            st.kept += 1
            kept.append((i, c))
    return kept, st


# --------------------------------------------------------------------------------------------------------------------
# Sources and split assignment.
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Source:
    path: str
    to: str = "train"
    only: tuple[str, ...] = ()
    valid: float = 0.0
    test: float = 0.0
    group: int = 1
    weight: float = 1.0
    crop: str | None = None
    splits: list[tuple[str, str]] = field(default_factory=list)  # (native split name or "", annotation file)


def parse_source(spec: str) -> Source:
    path, *opts = spec.split(",")
    s = Source(path=path)
    for o in opts:
        if "=" not in o:
            raise ValueError(f"source option {o!r} in {spec!r}: expected key=value")
        k, v = o.split("=", 1)
        if k == "to":
            if v not in OUT_SPLITS:
                raise ValueError(f"to={v}: expected one of {OUT_SPLITS}")
            s.to = v
        elif k == "only":
            s.only = tuple(v.split("+"))
        elif k in ("valid", "test"):
            setattr(s, k, float(v))
        elif k == "group":
            s.group = int(v)
        elif k == "weight":
            s.weight = float(v)
        elif k == "crop":
            parse_crop_mode(v)
            s.crop = v
        else:
            raise ValueError(f"unknown source option {k!r} in {spec!r}")
    if s.valid < 0 or s.test < 0 or s.valid + s.test >= 1 or s.group < 1 or s.weight < 0:
        raise ValueError(f"{spec!r}: need valid, test >= 0, valid + test < 1, group >= 1, weight >= 0")
    return s


def _single_annotation(folder: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(folder, "coco_annotations_*.json")))
    if len(hits) > 1:
        raise ValueError(f"several coco_annotations_*.json in {folder}: {hits}")
    return hits[0] if hits else None


def find_splits(src: Source) -> list[tuple[str, str]]:
    """[(native split or "" for a single-split root, annotation file)]."""
    multi = []
    for name in ("train", "val", "valid", "test"):
        ann = _single_annotation(os.path.join(src.path, name)) if os.path.isdir(os.path.join(src.path, name)) else None
        if ann and (not src.only or name in src.only):
            multi.append((name, ann))
    if multi:
        return multi
    for folder in (src.path, os.path.join(src.path, "coco")):
        ann = _single_annotation(folder) if os.path.isdir(folder) else None
        if ann:
            return [("", ann)]
    raise ValueError(f"{src.path}: no coco_annotations_*.json in {{train,val,test}}/, ./ or coco/")


def frame_index(image: dict) -> int:
    m = FRAME_RE.search(os.path.basename(image["file_name"]))
    return int(m.group(1)) if m else int(image["id"])


def assign_splits(images: list[dict], default: str, valid: float, test: float, group: int, seed: int
                  ) -> dict[int, str]:
    """image id -> output split. Whole groups of `group` consecutive frames go to one split (no pile leakage);
    round(valid * G) seeded-random groups to valid, round(test * G) to test, the rest to `default`."""
    groups = sorted({frame_index(im) // group for im in images})
    rng = np.random.default_rng(seed)
    perm = [groups[i] for i in rng.permutation(len(groups))]
    n_valid, n_test = int(round(valid * len(groups))), int(round(test * len(groups)))
    where = {g: "valid" for g in perm[:n_valid]}
    where.update({g: "test" for g in perm[n_valid:n_valid + n_test]})
    return {im["id"]: where.get(frame_index(im) // group, default) for im in images}


def weighted_copies(n: int, weight: float, rng: np.random.Generator) -> np.ndarray:
    """(n,) copy count per image: floor(weight) each, plus 1 for a seeded random round(frac * n) of them."""
    base = int(np.floor(weight))
    copies = np.full(n, base, np.int64)
    extra = int(round((weight - base) * n))
    copies[rng.permutation(n)[:extra]] += 1
    return copies


# --------------------------------------------------------------------------------------------------------------------
# Per-image work (runs in the worker pool).
# --------------------------------------------------------------------------------------------------------------------
def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """(h, w) 0/1 mask -> (size, size) 0/1: PIL bilinear on 0/255 (antialiased when shrinking), foreground >= 128."""
    from PIL import Image

    im = Image.fromarray((mask > 0).astype(np.uint8) * 255).resize((size, size), Image.BILINEAR)
    return (np.asarray(im) >= 128).astype(np.uint8)


def _write_pixels(src_path: str, rgb: np.ndarray | None, rect, full: bool, dst: str, fmt: str, quality: int,
                  size: int = 0):
    if full and not size and os.path.splitext(src_path)[1].lower() == (".png" if fmt == "png" else ".jpg"):
        try:
            os.link(src_path, dst)
        except OSError:
            shutil.copyfile(src_path, dst)
        return
    from PIL import Image

    x0, y0, w, h = rect
    im = Image.fromarray(np.ascontiguousarray(rgb[y0:y0 + h, x0:x0 + w]))
    if size:
        im = im.resize((size, size), Image.BILINEAR)
    if fmt == "png":
        im.save(dst, compress_level=1)
    else:
        im.save(dst, quality=quality, subsampling=0)


def process_image(task: dict) -> dict:
    """One source image -> its crops: [{file_name, width, height, anns: [{category_id, segmentation, bbox, area,
    iscrowd}]}] (ids are assigned by the caller) + DropStats."""
    from PIL import Image

    info, anns = task["image"], task["anns"]
    w, h = int(info["width"]), int(info["height"])
    masks = [decode_segmentation(a["segmentation"], h, w) for a in anns]
    rng = np.random.default_rng(task["rng_seed"])
    rects = []
    for _ in range(task["copies"]):
        for r in crop_rects(task["crop"], w, h, rng):
            if task["copies"] > 1 or r not in rects:
                rects.append(r)
    target = task.get("size", 0)
    if target and min(w, h) < target and task.get("smaller") == "skip":
        return {"split": task["split"], "source": task["source"], "crops": [], "stats": DropStats(), "skipped": 1}
    rgb = None
    out, stats = [], DropStats()
    for k, rect in enumerate(rects):
        full = rect == (0, 0, w, h)
        size = target if target and (rect[2], rect[3]) != (target, target) else 0  # 0 = native pixels, no resampling
        if size and rect[2] != rect[3]:
            raise ValueError(f"--size needs square crops, got {rect[2]}x{rect[3]} (crop none, non-square image)")
        if rgb is None and not (full and not size and task["format"] == "png"
                                and task["src_path"].lower().endswith(".png")):
            with Image.open(task["src_path"]) as im:
                rgb = np.asarray(im.convert("RGB"))
            if rgb.shape[:2] != (h, w):
                raise ValueError(f"{task['src_path']}: image {rgb.shape[1]}x{rgb.shape[0]}, annotation {w}x{h}")
        name = f"{task['tag']}_{k}.{'png' if task['format'] == 'png' else 'jpg'}"
        _write_pixels(task["src_path"], rgb, rect, full, os.path.join(task["out_dir"], name), task["format"],
                      task["quality"], size)
        kept, st = crop_instances(masks, rect, task["min_area"], task["min_visible"])  # rules in crop pixels
        if size:
            kept = [(i, m) for i, m in ((i, resize_mask(c, size)) for i, c in kept) if m.any()]
        stats.add(st)
        out_anns = [{"category_id": task["cat_map"][anns[i]["category_id"]],  # the NAME; main() sets the id
                     "segmentation": encode_mask(c),
                     "bbox": mask_bbox(c), "area": float(np.count_nonzero(c)),
                     "iscrowd": int(anns[i].get("iscrowd", 0))} for i, c in kept]
        ow, oh = (size, size) if size else (rect[2], rect[3])
        out.append({"file_name": name, "width": ow, "height": oh, "crop": list(rect), "anns": out_anns})
    return {"split": task["split"], "source": task["source"], "crops": out, "stats": stats, "skipped": 0}


# --------------------------------------------------------------------------------------------------------------------
def build_categories(category_lists: list[list[dict]], names_file: str | None) -> list[str]:
    """Output class names in label order: the --categories file, else first appearance (each source by id)."""
    if names_file:
        with open(names_file) as f:
            names = [ln.strip() for ln in f if ln.strip()]
    else:
        names = []
        for cats in category_lists:
            for c in sorted(cats, key=lambda c: c["id"]):
                if c["name"] not in names:
                    names.append(c["name"])
    for cats in category_lists:
        missing = [c["name"] for c in cats if c["name"] not in names]
        if missing:
            raise ValueError(f"categories {missing} not in the category list {names}")
    return names


def make_tasks(si: int, src: Source, native: str, ann_path: str, coco: dict, args) -> list[dict]:
    """Work items of one source annotation file; instances carry their category NAME (ids are set at the end)."""
    crops = {"train": args.crop_train, "valid": args.crop_valid, "test": args.crop_test}
    images = sorted(coco["images"], key=lambda im: im["id"])
    if args.limit:
        images = images[:args.limit]
    name_of = {c["id"]: c["name"] for c in coco["categories"]}
    root = os.path.dirname(os.path.abspath(ann_path))
    default = NATIVE_SPLITS[native] if native else src.to
    seed_base = [args.seed, si, ["", "train", "val", "valid", "test"].index(native)]
    if default == "train" and (src.valid or src.test):
        where = assign_splits(images, "train", src.valid, src.test, src.group, seed_base)
    else:
        where = {im["id"]: default for im in images}
    train_ids = [im["id"] for im in images if where[im["id"]] == "train"]
    copies = dict(zip(train_ids, weighted_copies(len(train_ids), src.weight, np.random.default_rng(seed_base + [1]))))
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    key = f"{src.path}" + (f" [{native}]" if native else "")
    tasks = []
    for im in images:
        split = where[im["id"]]
        n_copies = int(copies.get(im["id"], 1)) if split == "train" else 1
        if n_copies == 0:
            continue
        tag = f"s{si}{native[:2] if native else ''}_{int(im['id']):06d}"
        tasks.append({"image": im, "anns": by_img.get(im["id"], []), "split": split, "source": key,
                      "src_path": os.path.join(root, im["file_name"]),
                      "out_dir": os.path.join(args.out, split), "tag": tag, "copies": n_copies,
                      "crop": src.crop or crops[split], "rng_seed": seed_base + [2, int(im["id"])],
                      "cat_map": name_of, "min_area": args.min_area, "min_visible": args.min_visible,
                      "format": args.format, "quality": args.jpeg_quality, "size": args.size,
                      "smaller": args.smaller})
    return tasks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output root (must not exist or be empty)")
    ap.add_argument("--source", action="append", required=True, metavar="SPEC", help="PATH[,key=value...] (above)")
    ap.add_argument("--crop-train", default="random:2")
    ap.add_argument("--crop-valid", default="center")
    ap.add_argument("--crop-test", default="center")
    ap.add_argument("--min-area", type=float, default=16.0, help="drop cropped instances under this many pixels")
    ap.add_argument("--min-visible", type=float, default=0.25,
                    help="drop cropped instances keeping less than this fraction of their uncropped area")
    ap.add_argument("--categories", help="class names, one per line, in label order (default: first appearance)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", default="png", choices=["png", "jpg"])
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=0,
                    help="resize every crop to SIZE x SIZE (the training resolution, e.g. 432, 648, 720); "
                         "0 (default) or a crop already of that side = native pixels, no resampling")
    ap.add_argument("--smaller", default="upscale", choices=["upscale", "skip"],
                    help="--size: images whose short side is below SIZE (640x640 floating set at 720) are upscaled "
                         "(bilinear) or skipped")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images of every source split (smoke test)")
    args = ap.parse_args(argv)
    for m in (args.crop_train, args.crop_valid, args.crop_test):
        parse_crop_mode(m)

    if os.path.isdir(args.out) and os.listdir(args.out):
        sys.exit(f"{args.out} exists and is not empty")
    sources = [parse_source(s) for s in args.source]
    for src in sources:
        src.splits = find_splits(src)
    for s in OUT_SPLITS:
        os.makedirs(os.path.join(args.out, s), exist_ok=True)

    out = {s: {"images": [], "annotations": []} for s in OUT_SPLITS}
    counts: dict[str, dict[str, dict]] = {s: {} for s in OUT_SPLITS}
    category_lists = []
    next_img = next_ann = 1
    with Pool(args.workers) if args.workers > 1 else _Serial() as pool:
        for si, src in enumerate(sources):
            for native, ann_path in src.splits:  # one annotation file in memory at a time (floating train: 1.5 GB)
                print(f"{ann_path}: loading", flush=True)
                with open(ann_path) as f:
                    coco = json.load(f)
                category_lists.append(coco["categories"])
                if args.categories:  # fail early on a name outside the given list
                    build_categories(category_lists, args.categories)
                tasks = make_tasks(si, src, native, ann_path, coco, args)
                del coco
                for n, res in enumerate(pool.imap(process_image, tasks, chunksize=8)):
                    c = counts[res["split"]].setdefault(res["source"], {"source_images": 0, "crops": 0,
                                                                        "empty_crops": 0, "skipped_smaller": 0,
                                                                        "stats": DropStats()})
                    c["source_images"] += 1
                    c["skipped_smaller"] += res["skipped"]
                    c["stats"].add(res["stats"])
                    for crop in res["crops"]:
                        c["crops"] += 1
                        c["empty_crops"] += not crop["anns"]
                        out[res["split"]]["images"].append({"id": next_img, "file_name": crop["file_name"],
                                                            "width": crop["width"], "height": crop["height"],
                                                            "crop_xywh": crop["crop"]})
                        for a in crop["anns"]:
                            out[res["split"]]["annotations"].append({"id": next_ann, "image_id": next_img, **a})
                            next_ann += 1
                        next_img += 1
                    if (n + 1) % 500 == 0:
                        print(f"  {n + 1}/{len(tasks)} source images", flush=True)
                del tasks

    names = build_categories(category_lists, args.categories)
    for s in OUT_SPLITS:
        for a in out[s]["annotations"]:
            a["category_id"] = names.index(a["category_id"]) + 1  # name -> output id
    cats = [{"id": i + 1, "name": n, "supercategory": "none"} for i, n in enumerate(names)]
    report = {"args": vars(args), "categories": names, "splits": {}}
    for s in OUT_SPLITS:
        with open(os.path.join(args.out, s, "_annotations.coco.json"), "w") as f:
            json.dump({"info": {"description": "prepare_square_crops.py"}, "licenses": [], "categories": cats,
                       **out[s]}, f)
        report["splits"][s] = {k: {**{kk: vv for kk, vv in v.items() if kk != "stats"}, **vars(v["stats"])}
                               for k, v in counts[s].items()}
        print(f"{s}: {len(out[s]['images'])} images, {len(out[s]['annotations'])} annotations")
        for k, v in report["splits"][s].items():
            print(f"  {k}: {v['source_images']} source images -> {v['crops']} crops ({v['empty_crops']} empty), "
                  f"instances kept {v['kept']}, dropped {v['dropped_area']} < {args.min_area:g} px, "
                  f"{v['dropped_visible']} < {args.min_visible:g} visible"
                  + (f", {v['skipped_smaller']} skipped (smaller than --size)" if v["skipped_smaller"] else ""))
        if not out[s]["images"]:
            print(f"  WARNING: {s} is empty (rfdetr needs every split)")
    with open(os.path.join(args.out, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return 0


class _Serial:
    """Pool stand-in for --workers 1 (and tests)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @staticmethod
    def imap(fn, it, chunksize=1):
        return map(fn, it)


if __name__ == "__main__":
    sys.exit(main())
