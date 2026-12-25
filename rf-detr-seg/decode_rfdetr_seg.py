#!/usr/bin/env python3
"""Reference pre/post-processing for an RF-DETR-Seg ONNX/TensorRT export (rfdetr 1.12.1).

Pure NumPy in and out, so the same functions can back a ROS 2 node behind Isaac ROS's TensorRTNode. See
INFERENCE_NOTES.md (next to this file) for the source facts every step reproduces.

  # run an ONNX export on one image, write one mono8 mask per instance (full source resolution)
  python3 decode_rfdetr_seg.py --onnx out/rfdetr-seg-small.onnx --image img.png --out-dir /tmp/masks

  # same, as two overlapping square tiles (1280x720: x 0..719 and 560..1279) merged into the full frame
  python3 decode_rfdetr_seg.py --onnx out/rfdetr-seg-medium.onnx --image img.png --fit tiles --out-dir /tmp/masks

  # parity check against rfdetr's own predict() (needs rfdetr installed; runs on CPU)
  python3 decode_rfdetr_seg.py --onnx out/rfdetr-seg-small.onnx --image img.png --compare \
      --checkpoint out/checkpoint_best_total.pth --size small

Graph contract (static export, batch 1):
  input  "input"  float32 [1, 3, H, W]   RGB, /255, ImageNet mean/std, bilinear resize (no antialias, half-pixel)
  output "dets"   float32 [1, Q, 4]      cx, cy, w, h normalised to the network input
  output "labels" float32 [1, Q, C+1]    per-class logits (sigmoid, not softmax); slot C is the untrained no-object
  output "masks"  float32 [1, Q, H/4, W/4] mask logits over the whole network input; foreground where logit > 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------------------------------------------------
# Geometry: where the image content sits inside the network input.
# --------------------------------------------------------------------------------------------------------------------
def isaac_letterbox_rect(src_w: int, src_h: int, net_w: int, net_h: int) -> tuple[int, int, int, int]:
    """Content rectangle (x0, y0, w, h) in network pixels of the Isaac ROS 3.x/4.x letterbox.

    Reproduces the maintainer's YOLOv8 -> FoundationPose pipeline (isaac_ros_custom_bringup/isaac_ros_3): the DNN image
    encoder's ResizeNode with keep_aspect_ratio=True runs GXF tensor_ops Resize, whose GetScaledROI
    (gxf_isaac_tensorops/.../core/GeometryTransforms.cpp:45-55) truncates the scaled side to int and centres it with
    integer division; the rest of the frame is filled with 0 (black, FillBuffer at :300-305) BEFORE /255 and
    mean/std normalisation. 1280x720 -> 640: (0, 140, 640, 360); -> 432: (0, 94, 432, 243); -> 384: (0, 84, 384, 216).
    """
    if src_w * net_h >= net_w * src_h:  # wider than the network input: full width, bands top and bottom
        ch = int((src_h / src_w) * net_w)
        return 0, (net_h - ch) // 2, net_w, ch
    cw = int((src_w / src_h) * net_h)  # taller: full height, bands left and right
    return (net_w - cw) // 2, 0, cw, net_h


TILE_MIN_OVERLAP = 0.1  # least overlap of neighbouring tiles, as a fraction of the tile side


def tile_rects(src_w: int, src_h: int, min_overlap: float = TILE_MIN_OVERLAP) -> list[tuple[int, int, int, int]]:
    """Square tiles (x0, y0, side, side) of side min(w, h) covering the whole image along its long axis.

    The fewest tiles whose neighbours overlap by at least min_overlap * side, spread evenly with the first and last
    tile on the image borders: 1280x720 -> x0 = 0, 560 (overlap 160); 1920x1080 -> x0 = 0, 840 (overlap 240). A square
    image gives one tile, the whole image. prepare_square_crops.py builds its `tiles` crops from the same function.
    """
    side = min(src_w, src_h)
    long_ = max(src_w, src_h)
    if long_ == side:
        return [(0, 0, side, side)]
    ov = int(np.ceil(min_overlap * side))
    n = max(2, int(np.ceil((long_ - ov) / (side - ov))))
    starts = [int(round(i * (long_ - side) / (n - 1))) for i in range(n)]
    return [(s, 0, side, side) if src_w >= src_h else (0, s, side, side) for s in starts]


def inner_edges(crop: tuple[int, int, int, int], src_w: int, src_h: int) -> tuple[bool, bool, bool, bool]:
    """Which sides (left, top, right, bottom) of a crop lie inside the image, i.e. cut through the scene."""
    x0, y0, w, h = crop
    return x0 > 0, y0 > 0, x0 + w < src_w, y0 + h < src_h


def touches_inner_edge(boxes_xyxy: np.ndarray, crop: tuple[int, int, int, int], src_w: int, src_h: int,
                       tol: float = 2.0) -> np.ndarray:
    """(N,) bool: the box reaches within tol pixels of a crop side that lies inside the image (a part cut there)."""
    x0, y0, w, h = crop
    left, top, right, bottom = inner_edges(crop, src_w, src_h)
    b = np.asarray(boxes_xyxy, np.float64).reshape(-1, 4)
    hit = np.zeros(len(b), bool)
    if left:
        hit |= b[:, 0] <= x0 + tol
    if top:
        hit |= b[:, 1] <= y0 + tol
    if right:
        hit |= b[:, 2] >= x0 + w - tol
    if bottom:
        hit |= b[:, 3] >= y0 + h - tol
    return hit


@dataclass(frozen=True)
class Placement:
    """Image content rectangle inside the network input, in normalised network coordinates.

    rfdetr itself stretches the whole image onto the input: x0=y0=0, w=h=1 (the default). A letterboxing encoder
    (aspect kept, padding added) puts the content in a sub-rectangle; decode() maps boxes and masks back from it.
    """

    x0: float = 0.0
    y0: float = 0.0
    w: float = 1.0
    h: float = 1.0
    # Source sub-rectangle (x0, y0, w, h) in source pixels that was fed to the network; None = the whole image.
    crop: tuple[int, int, int, int] | None = None

    @staticmethod
    def center_crop(src_w: int, src_h: int) -> "Placement":
        """The central square of the source (e.g. 1280x720 -> x 280..999, all rows), stretched over the whole input.

        The square keeps the camera's proportions at full vertical resolution; the outer columns are not seen.
        """
        side = min(src_w, src_h)
        return Placement(crop=((src_w - side) // 2, (src_h - side) // 2, side, side))

    @staticmethod
    def tiles(src_w: int, src_h: int, min_overlap: float = TILE_MIN_OVERLAP) -> list["Placement"]:
        """The overlapping square tiles of tile_rects(), each stretched over the whole input (1280x720: x 0 and 560)."""
        return [Placement(crop=r) for r in tile_rects(src_w, src_h, min_overlap)]

    @staticmethod
    def letterbox(src_w: int, src_h: int, net_w: int, net_h: int) -> "Placement":
        """The Isaac ROS letterbox (isaac_letterbox_rect), snapped to its integer pixel rectangle."""
        x0, y0, cw, ch = isaac_letterbox_rect(src_w, src_h, net_w, net_h)
        return Placement(x0 / net_w, y0 / net_h, cw / net_w, ch / net_h)

    def pixel_rect(self, net_w: int, net_h: int) -> tuple[int, int, int, int]:
        """(x0, y0, w, h) in network pixels (exact for placements built from integer rectangles)."""
        return (round(self.x0 * net_w), round(self.y0 * net_h), round(self.w * net_w), round(self.h * net_h))


def _axis_weights(out_n: int, src_n: int, start: float, span: float):
    """Bilinear taps (half-pixel centres, no antialias), the convention of torch F.interpolate(align_corners=False).

    Output pixel i samples source coordinate start + (i + 0.5) * span / out_n - 0.5, clamped to [0, src_n - 1], exactly
    as torch does; with start=0 and span=src_n this is torch's own formula. Returns (i0, i1, frac).
    """
    pos = start + (np.arange(out_n, dtype=np.float64) + 0.5) * (span / out_n) - 0.5
    pos = np.clip(pos, 0.0, src_n - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, src_n - 1)
    return i0, i1, (pos - i0).astype(np.float32)


def bilinear_resize(src: np.ndarray, out_h: int, out_w: int, roi: tuple[float, float, float, float] | None = None):
    """Resize (K, h, w) float32 to (K, out_h, out_w); optionally from a source sub-rectangle roi=(x0, y0, w, h) pixels."""
    k, sh, sw = src.shape
    x0, y0, rw, rh = roi if roi is not None else (0.0, 0.0, float(sw), float(sh))
    xi0, xi1, fx = _axis_weights(out_w, sw, x0, rw)
    yi0, yi1, fy = _axis_weights(out_h, sh, y0, rh)
    horiz = src[:, :, xi0] * (1 - fx) + src[:, :, xi1] * fx  # (K, sh, out_w)
    fy = fy[:, None]
    return horiz[:, yi0, :] * (1 - fy) + horiz[:, yi1, :] * fy


# --------------------------------------------------------------------------------------------------------------------
# Preprocessing (what Isaac ROS's DNN image encoder must reproduce).
# --------------------------------------------------------------------------------------------------------------------
def _resize_rgb(rgb: np.ndarray, out_h: int, out_w: int, pil: bool) -> np.ndarray:
    """HxWx3 uint8 -> (3, out_h, out_w) float32 in [0, 1]. Same size (a native tile, e.g. 720x720 at 720): no resize."""
    if rgb.shape[:2] == (out_h, out_w):
        return rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    if pil:  # PIL BILINEAR antialiases when downscaling: what rfdetr's torchvision training/val pipeline feeds the model
        from PIL import Image

        rgb = np.asarray(Image.fromarray(rgb).resize((out_w, out_h), Image.BILINEAR))
        return rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return bilinear_resize(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, out_h, out_w)


def preprocess(rgb: np.ndarray, net_h: int, net_w: int, letterbox: bool = False,
               mean=IMAGENET_MEAN, std=IMAGENET_STD, pil_resize: bool = False,
               center_crop: bool = False) -> tuple[np.ndarray, Placement]:
    """HxWx3 uint8 RGB -> ((1, 3, net_h, net_w) float32, Placement).

    Default = rfdetr's predict(): stretch-resize the whole image (aspect not kept), bilinear, half-pixel, no antialias,
    then (x/255 - mean)/std.

    letterbox=True = the Isaac ROS DNN image encoder with keep_aspect_ratio=True, as the maintainer's YOLOv8 ->
    FoundationPose pipelines used it: the aspect is kept, the scaled image is centred (isaac_letterbox_rect; for
    1280x720 bands top and bottom) and the bands are BLACK pixels (0) that are normalised like the image, i.e. they
    hold (0 - mean)/std in the tensor (GXF fills the resize output with 0 before ImageToTensor /255 and
    ImageTensorNormalizeNode). rfdetr itself never letterboxes.

    pil_resize=True resizes like rfdetr's training/validation pipeline without rfdetr[augment] (PIL bilinear,
    antialiased) instead of like predict() (see INFERENCE_NOTES.md, "Antialias").
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB, got {rgb.shape}")
    if letterbox and center_crop:
        raise ValueError("choose letterbox or center_crop, not both")
    src_h, src_w = rgb.shape[:2]
    m = np.asarray(mean, np.float32)[:, None, None]
    s = np.asarray(std, np.float32)[:, None, None]
    if center_crop:  # central square, stretched onto the (square) input: proportions kept, outer columns dropped
        place = Placement.center_crop(src_w, src_h)
        return preprocess_crop(rgb, place.crop, net_h, net_w, mean, std, pil_resize), place
    if not letterbox:
        return ((_resize_rgb(rgb, net_h, net_w, pil_resize) - m) / s)[None].astype(np.float32), Placement()
    ox, oy, cw, ch = isaac_letterbox_rect(src_w, src_h, net_w, net_h)
    out = np.broadcast_to((0.0 - m) / s, (3, net_h, net_w)).copy()  # black bands, normalised
    out[:, oy:oy + ch, ox:ox + cw] = (_resize_rgb(rgb, ch, cw, pil_resize) - m) / s
    return out[None].astype(np.float32), Placement.letterbox(src_w, src_h, net_w, net_h)


def preprocess_crop(rgb: np.ndarray, crop: tuple[int, int, int, int], net_h: int, net_w: int,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD, pil_resize: bool = False) -> np.ndarray:
    """Source sub-rectangle crop=(x0, y0, w, h) stretched over the whole input -> (1, 3, net_h, net_w) float32."""
    x0, y0, w, h = crop
    m = np.asarray(mean, np.float32)[:, None, None]
    s = np.asarray(std, np.float32)[:, None, None]
    sub = np.ascontiguousarray(rgb[y0:y0 + h, x0:x0 + w])
    return ((_resize_rgb(sub, net_h, net_w, pil_resize) - m) / s)[None].astype(np.float32)


def preprocess_tiles(rgb: np.ndarray, net_h: int, net_w: int, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                     pil_resize: bool = False, min_overlap: float = TILE_MIN_OVERLAP
                     ) -> tuple[np.ndarray, list[Placement]]:
    """HxWx3 uint8 RGB -> ((T, 3, net_h, net_w) float32, T Placements): the overlapping square tiles (tile_rects),
    each preprocessed like center_crop (crop -> resize to the input -> normalise). 1280x720: T = 2."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB, got {rgb.shape}")
    places = Placement.tiles(rgb.shape[1], rgb.shape[0], min_overlap)
    batch = np.concatenate([preprocess_crop(rgb, p.crop, net_h, net_w, mean, std, pil_resize) for p in places])
    return batch, places


# --------------------------------------------------------------------------------------------------------------------
# Decoding.
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Instances:
    """Per-instance results in source-image pixels, sorted by descending score."""

    boxes_xyxy: np.ndarray  # (N, 4) float32, pixels, clamped to the image
    class_ids: np.ndarray  # (N,) int64 model label index (0-based); COCO category id = class_id + 1 for our dataset
    scores: np.ndarray  # (N,) float32 sigmoid probability
    query_index: np.ndarray  # (N,) int64 source query row (repeats if one query scores on two classes)
    masks: np.ndarray  # (N, H, W) uint8 mono8, 255 = object, 0 = background
    extra: dict = field(default_factory=dict)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32), -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-x))


def decode(dets: np.ndarray, labels: np.ndarray, masks: np.ndarray, image_hw: tuple[int, int],
           threshold: float = 0.5, num_select: int | None = None, placement: Placement = Placement(),
           exclude_class_ids: tuple[int, ...] = (), mask_value: int = 255, mask_mapping: str = "direct",
           net_hw: tuple[int, int] | None = None) -> Instances:
    """Decode one image's raw outputs into per-instance boxes/classes/scores/full-resolution mono8 masks.

    Mirrors rfdetr PostProcess.forward + _postprocess_masks (models/postprocess.py): sigmoid over every (query, class)
    pair, take the top num_select pairs by score over the flattened Q*C grid (stable, ties by lower flat index), then
    keep score > threshold. Boxes cxcywh-normalised -> xyxy pixels, clamped. Mask logits of the selected query are
    bilinearly resized (half-pixel, no antialias) straight to the source size, foreground = logit > 0.

    Args:
        dets, labels, masks: raw outputs, with or without the leading batch axis of 1.
        image_hw: (height, width) of the ORIGINAL image the masks are wanted at (e.g. 720, 1280).
        threshold: keep score > threshold (rfdetr predict() default 0.5).
        num_select: top-k cap before thresholding; None = Q (what an rfdetr export's metadata says for Seg models).
        placement: where the image content sat in the network input (default: stretched over all of it).
        exclude_class_ids: label slots never to report, e.g. (num_classes,) for the no-object slot. rfdetr predict()
            with a float threshold excludes nothing.
        mask_value: value written for foreground pixels (255 for a viewable mono8; FoundationPose only needs != 0).
        mask_mapping: how a mask returns from the network input to the source image.
            "direct": crop the content rectangle out of the mask-logit map and resize it to the source size in ONE
                bilinear step, foreground = logit > 0 (rfdetr's own postprocess when placement is the full input).
            "isaac": the maintainer's Isaac ROS chain, step by step: binary mono8 mask at network resolution
                (logits bilinearly upsampled to net_hw, > 0), CropNode cuts the content rectangle out (integer pixels),
                ResizeNode (linear, keep_aspect_ratio=False) scales it to the source size, FoundationPose takes
                every pixel > 0 (so the linear resize dilates the edge by up to one source-scale pixel).
        net_hw: (height, width) of the network input; required for mask_mapping="isaac".
    """
    dets, labels, masks = (a[0] if a.ndim == n + 1 else a for a, n in ((dets, 2), (labels, 2), (masks, 3)))
    q, c = labels.shape
    if dets.shape != (q, 4) or masks.shape[0] != q:
        raise ValueError(f"inconsistent shapes dets={dets.shape} labels={labels.shape} masks={masks.shape}")
    img_h, img_w = int(image_hw[0]), int(image_hw[1])

    scores_all = _sigmoid(labels)
    if exclude_class_ids:
        scores_all[:, list(exclude_class_ids)] = -np.inf
    flat = scores_all.reshape(-1)
    k = min(q if num_select is None else num_select, flat.size)
    order = np.lexsort((np.arange(flat.size), -flat))[:k]  # descending score, ascending flat index (torch stable)
    order = order[flat[order] > threshold]
    scores = flat[order].astype(np.float32)
    qidx = (order // c).astype(np.int64)
    cls = (order % c).astype(np.int64)

    # Boxes: network-normalised cxcywh -> content-normalised -> source pixels (of the crop, then offset into the image).
    cx0, cy0, cw0, ch0 = placement.crop if placement.crop is not None else (0, 0, img_w, img_h)
    cx, cy, bw, bh = dets[qidx].astype(np.float32).T
    bw, bh = np.maximum(bw, 0), np.maximum(bh, 0)  # box_ops.box_cxcywh_to_xyxy clamps w/h at 0
    x1 = (cx - bw / 2 - placement.x0) / placement.w * cw0 + cx0
    x2 = (cx + bw / 2 - placement.x0) / placement.w * cw0 + cx0
    y1 = (cy - bh / 2 - placement.y0) / placement.h * ch0 + cy0
    y2 = (cy + bh / 2 - placement.y0) / placement.h * ch0 + cy0
    boxes = np.stack([np.clip(x1, cx0, cx0 + cw0), np.clip(y1, cy0, cy0 + ch0),
                      np.clip(x2, cx0, cx0 + cw0), np.clip(y2, cy0, cy0 + ch0)], 1)

    out = np.zeros((len(qidx), img_h, img_w), np.uint8)
    for start in range(0, len(qidx), 16):  # chunked to bound memory at 1280x720
        sel = qidx[start:start + 16]
        fg = masks_to_source(masks[sel], (ch0, cw0), placement, mask_mapping, net_hw)  # at crop size
        out[start:start + len(sel), cy0:cy0 + ch0, cx0:cx0 + cw0] = np.where(fg, mask_value, 0).astype(np.uint8)
    return Instances(boxes.astype(np.float32), cls, scores, qidx, out)


def masks_to_source(mask_logits: np.ndarray, image_hw: tuple[int, int], placement: Placement = Placement(),
                    mask_mapping: str = "direct", net_hw: tuple[int, int] | None = None) -> np.ndarray:
    """(K, Hm, Wm) mask logits over the whole network input -> (K, H, W) bool foreground in source pixels.

    See decode() for the two mappings. Both use bilinear, half-pixel-centre resampling (torch align_corners=False /
    OpenCV INTER_LINEAR convention); NPP's exact sample positions in the Isaac ROS ResizeNode are not verified.
    """
    img_h, img_w = int(image_hw[0]), int(image_hw[1])
    logits = mask_logits.astype(np.float32)
    if mask_mapping == "direct":
        hm, wm = logits.shape[1:]
        roi = (placement.x0 * wm, placement.y0 * hm, placement.w * wm, placement.h * hm)
        return bilinear_resize(logits, img_h, img_w, roi) > 0.0
    if mask_mapping == "isaac":
        if net_hw is None:
            raise ValueError("mask_mapping='isaac' needs net_hw")
        net_h, net_w = int(net_hw[0]), int(net_hw[1])
        ox, oy, cw, ch = placement.pixel_rect(net_w, net_h)
        if logits.shape[1:] != (net_h, net_w):
            logits = bilinear_resize(logits, net_h, net_w)
        binary = (logits > 0.0).astype(np.float32)[:, oy:oy + ch, ox:ox + cw]  # mono8 mask, CropNode BBOX
        # ResizeNode interpolates 0/255 linearly and rounds to uint8; FoundationPose keeps mask > 0
        # (foundationpose_sampling.cpp:486, :503), i.e. an interpolated value >= 0.5/255.
        return bilinear_resize(binary, img_h, img_w) >= 0.5 / 255.0
    raise ValueError(f"unknown mask_mapping {mask_mapping!r}")


# --------------------------------------------------------------------------------------------------------------------
# Tiles: several square crops of one image, decoded into the full frame and merged.
# --------------------------------------------------------------------------------------------------------------------
def _rect_intersection(a, b):
    """Intersection of two (x0, y0, w, h) rectangles as (x0, y0, x1, y1), or None."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def merge_tiles(per_tile: list[Instances], crops: list[tuple[int, int, int, int]], image_hw: tuple[int, int],
                iou_threshold: float = 0.5, edge_tol: float = 2.0, max_dets: int | None = None,
                join_cut: bool = False) -> Instances:
    """Merge the full-frame Instances of overlapping tiles into one set (greedy NMS per class, across tiles only).

    Candidates are visited with those whose box does NOT touch an inner side of their tile first (a part cut by the
    tile boundary is better seen by the other tile), then by descending score. A candidate is dropped when a kept
    detection of the same class from ANOTHER tile overlaps it with mask IoU > iou_threshold, the IoU being taken over
    the region both tiles see: a part cut by tile A's edge is only partly in A's mask, but inside the overlap it
    matches tile B's whole mask. Detections of the same tile never suppress each other (as in the single-crop modes).
    join_cut (opt-in, default off): when the dropped and the kept detection are BOTH cut by an inner tile side (a
    part longer than the overlap, cut in every tile), the kept one becomes the union of the two (mask OR, box union,
    higher score) instead of one piece.
    Result sorted by descending score; extra["tile"] holds the source tile index, extra["touches_edge"] the cut flag.
    """
    img_h, img_w = int(image_hw[0]), int(image_hw[1])
    if len(per_tile) != len(crops):
        raise ValueError(f"{len(per_tile)} tile results for {len(crops)} crops")
    tile = np.concatenate([np.full(len(t.scores), i, np.int64) for i, t in enumerate(per_tile)])
    boxes = np.concatenate([t.boxes_xyxy for t in per_tile]).reshape(-1, 4)
    cls = np.concatenate([t.class_ids for t in per_tile])
    scores = np.concatenate([t.scores for t in per_tile])
    qidx = np.concatenate([t.query_index for t in per_tile])
    touch = np.concatenate([touches_inner_edge(t.boxes_xyxy, crops[i], img_w, img_h, edge_tol)
                            for i, t in enumerate(per_tile)]) if len(tile) else np.zeros(0, bool)
    masks = [t.masks for t in per_tile]
    src = [(i, j) for i, t in enumerate(per_tile) for j in range(len(t.scores))]
    joined: dict[int, np.ndarray] = {}  # join_cut: kept index -> union mask

    def mask(n):
        if n in joined:
            return joined[n]
        i, j = src[n]
        return masks[i][j]

    shared = {(a, b): _rect_intersection(crops[a], crops[b]) for a in range(len(crops)) for b in range(len(crops))}
    order = np.lexsort((-scores, touch.astype(np.int8)))  # untouched first, then higher score
    kept: list[int] = []
    for n in order:
        drop = False
        for k in kept:
            if cls[k] != cls[n] or tile[k] == tile[n]:
                continue
            r = shared[(int(tile[k]), int(tile[n]))]
            if r is None:
                continue
            # boxes clipped to the shared region must meet, else the masks cannot overlap there
            if (min(boxes[k, 2], boxes[n, 2], r[2]) <= max(boxes[k, 0], boxes[n, 0], r[0])
                    or min(boxes[k, 3], boxes[n, 3], r[3]) <= max(boxes[k, 1], boxes[n, 1], r[1])):
                continue
            mk = mask(k)[r[1]:r[3], r[0]:r[2]] > 0
            mn = mask(n)[r[1]:r[3], r[0]:r[2]] > 0
            inter = np.count_nonzero(mk & mn)
            union = np.count_nonzero(mk) + np.count_nonzero(mn) - inter
            if union and inter / union > iou_threshold:
                drop = True
                if join_cut and touch[k] and touch[n]:
                    joined[k] = np.maximum(mask(k), mask(n))
                    boxes[k] = [min(boxes[k, 0], boxes[n, 0]), min(boxes[k, 1], boxes[n, 1]),
                                max(boxes[k, 2], boxes[n, 2]), max(boxes[k, 3], boxes[n, 3])]
                    scores[k] = max(scores[k], scores[n])
                break
        if not drop:
            kept.append(int(n))
    kept_arr = np.asarray(kept, np.int64)
    kept_arr = kept_arr[np.lexsort((kept_arr, -scores[kept_arr]))] if len(kept_arr) else kept_arr
    if max_dets is not None:
        kept_arr = kept_arr[:max_dets]
    out_masks = (np.stack([mask(n) for n in kept_arr]) if len(kept_arr)
                 else np.zeros((0, img_h, img_w), np.uint8))
    return Instances(boxes[kept_arr].astype(np.float32), cls[kept_arr], scores[kept_arr].astype(np.float32),
                     qidx[kept_arr], out_masks, {"tile": tile[kept_arr], "touches_edge": touch[kept_arr]})


def decode_tiles(dets: np.ndarray, labels: np.ndarray, masks: np.ndarray, image_hw: tuple[int, int],
                 placements: list[Placement], threshold: float = 0.5, num_select: int | None = None,
                 exclude_class_ids: tuple[int, ...] = (), mask_value: int = 255, mask_mapping: str = "direct",
                 net_hw: tuple[int, int] | None = None, iou_threshold: float = 0.5, edge_tol: float = 2.0,
                 max_dets: int | None = None, join_cut: bool = False) -> Instances:
    """Decode the batched raw outputs of T tiles ((T, Q, 4), (T, Q, C+1), (T, Q, Hm, Wm); tile t = placements[t])
    into full-frame Instances, each tile like decode() with its Placement(crop=tile), then merge_tiles()."""
    if not (len(dets) == len(labels) == len(masks) == len(placements)):
        raise ValueError(f"batch sizes dets={len(dets)} labels={len(labels)} masks={len(masks)} "
                         f"placements={len(placements)} differ")
    per_tile = [decode(dets[t], labels[t], masks[t], image_hw, threshold=threshold, num_select=num_select,
                       placement=p, exclude_class_ids=exclude_class_ids, mask_value=mask_value,
                       mask_mapping=mask_mapping, net_hw=net_hw) for t, p in enumerate(placements)]
    return merge_tiles(per_tile, [p.crop for p in placements], image_hw, iou_threshold, edge_tol, max_dets, join_cut)


# --------------------------------------------------------------------------------------------------------------------
# ONNX Runtime runner + export metadata.
# --------------------------------------------------------------------------------------------------------------------
def read_export_metadata(onnx_path: str) -> dict:
    """The 'rfdetr_inference' JSON rfdetr embeds in the ONNX metadata_props (class names, num_select, mean/std...)."""
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    for prop in model.metadata_props:
        if prop.key == "rfdetr_inference":
            return json.loads(prop.value)
    return {}


class OnnxRunner:
    def __init__(self, onnx_path: str, threads: int = 4):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        batch, _, self.net_h, self.net_w = inp.shape
        # rfdetr exports batch 1 unless dynamic_batch=True (axis 0 then symbolic, "batch"); a static batch B > 1 is
        # also accepted when the input batch matches it exactly.
        self.static_batch = batch if isinstance(batch, int) else None
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.meta = read_export_metadata(onnx_path)

    def __call__(self, nchw: np.ndarray) -> dict[str, np.ndarray]:
        """(B, 3, H, W) -> outputs with batch B: one run if the export takes batch B, else one run per image."""
        if self.static_batch is None or self.static_batch == len(nchw):
            return dict(zip(self.output_names, self.session.run(None, {self.input_name: nchw})))
        runs = [self.session.run(None, {self.input_name: nchw[i:i + 1]}) for i in range(len(nchw))]
        return {name: np.concatenate([r[k] for r in runs]) for k, name in enumerate(self.output_names)}


def default_exclusions(meta: dict, num_logit_slots: int) -> tuple[int, ...]:
    """Label slots with no class name (fine-tuned models: the trailing no-object slot)."""
    named = {int(k) for k in meta.get("class_id_to_name", {})}
    if not named:
        return ()
    return tuple(i for i in range(num_logit_slots) if i not in named)


def load_rgb(path: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


FITS = ("stretch", "letterbox", "center_crop", "tiles")


def run_image(runner: OnnxRunner, rgb: np.ndarray, threshold: float, letterbox: bool = False,
              keep_unnamed: bool = False, pil_resize: bool = False, mask_mapping: str = "direct",
              center_crop: bool = False, fit: str | None = None, tile_iou: float = 0.5,
              tile_min_overlap: float = TILE_MIN_OVERLAP, tile_join_cut: bool = False) -> Instances:
    """Preprocess, run and decode one image. fit: one of FITS; None = from the older letterbox/center_crop flags.

    fit="tiles": the overlapping square tiles (1280x720: 2) go through the network as one batch (or one run each if
    the export has a static batch of 1), then decode_tiles() merges them (tile_iou = merge mask-IoU threshold)."""
    if fit is None:
        fit = "letterbox" if letterbox else "center_crop" if center_crop else "stretch"
    if fit not in FITS:
        raise ValueError(f"unknown fit {fit!r}, expected one of {FITS}")
    mean = tuple(runner.meta.get("means", IMAGENET_MEAN))
    std = tuple(runner.meta.get("stds", IMAGENET_STD))
    if fit == "tiles":
        nchw, places = preprocess_tiles(rgb, runner.net_h, runner.net_w, mean, std, pil_resize, tile_min_overlap)
        raw = runner(nchw)
        excl = () if keep_unnamed else default_exclusions(runner.meta, raw["labels"].shape[-1])
        return decode_tiles(raw["dets"], raw["labels"], raw["masks"], rgb.shape[:2], places, threshold=threshold,
                            num_select=runner.meta.get("num_select"), exclude_class_ids=excl,
                            mask_mapping=mask_mapping, net_hw=(runner.net_h, runner.net_w), iou_threshold=tile_iou,
                            join_cut=tile_join_cut)
    nchw, place = preprocess(rgb, runner.net_h, runner.net_w, letterbox=fit == "letterbox", mean=mean, std=std,
                             pil_resize=pil_resize, center_crop=fit == "center_crop")
    raw = runner(nchw)
    excl = () if keep_unnamed else default_exclusions(runner.meta, raw["labels"].shape[-1])
    return decode(raw["dets"], raw["labels"], raw["masks"], rgb.shape[:2], threshold=threshold,
                  num_select=runner.meta.get("num_select"), placement=place, exclude_class_ids=excl,
                  mask_mapping=mask_mapping, net_hw=(runner.net_h, runner.net_w))


def write_outputs(inst: Instances, out_dir: str, class_names: dict[int, str]) -> None:
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for i in range(len(inst.scores)):
        name = f"inst_{i:03d}_cls{int(inst.class_ids[i])}.png"
        Image.fromarray(inst.masks[i], mode="L").save(os.path.join(out_dir, name))
        summary.append({"mask": name, "class_id": int(inst.class_ids[i]),
                        "class_name": class_names.get(int(inst.class_ids[i]), ""),
                        "score": round(float(inst.scores[i]), 4),
                        "box_xyxy": [round(float(v), 1) for v in inst.boxes_xyxy[i]],
                        "mask_pixels": int((inst.masks[i] > 0).sum())})
    with open(os.path.join(out_dir, "instances.json"), "w") as f:
        json.dump(summary, f, indent=1)


# --------------------------------------------------------------------------------------------------------------------
# --compare: check against rfdetr itself.
# --------------------------------------------------------------------------------------------------------------------
def _load_rfdetr_model(size: str, checkpoint: str | None):
    import rfdetr

    cls = {"nano": rfdetr.RFDETRSegNano, "small": rfdetr.RFDETRSegSmall, "medium": rfdetr.RFDETRSegMedium,
           "large": rfdetr.RFDETRSegLarge}[size]
    return cls.from_checkpoint(checkpoint) if checkpoint else cls()


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def _report(tag: str, ours: Instances, ref_boxes, ref_cls, ref_scores, ref_masks, box_tol: float, score_tol: float,
            iou_min: float) -> bool:
    n_ours, n_ref = len(ours.scores), len(ref_scores)
    ok = n_ours == n_ref
    print(f"[{tag}] detections: ours={n_ours} rfdetr={n_ref}")
    worst_box = worst_score = 0.0
    worst_iou = 1.0
    for i in range(min(n_ours, n_ref)):
        same_cls = int(ours.class_ids[i]) == int(ref_cls[i])
        dbox = float(np.abs(ours.boxes_xyxy[i] - ref_boxes[i]).max())
        dscore = abs(float(ours.scores[i]) - float(ref_scores[i]))
        iou = _mask_iou(ours.masks[i], ref_masks[i])
        worst_box, worst_score, worst_iou = max(worst_box, dbox), max(worst_score, dscore), min(worst_iou, iou)
        if not same_cls or dbox > box_tol or dscore > score_tol or iou < iou_min:
            ok = False
            print(f"  #{i}: cls {ours.class_ids[i]} vs {ref_cls[i]}  |dbox|={dbox:.3f}px  |dscore|={dscore:.5f}  "
                  f"maskIoU={iou:.4f}")
    print(f"  worst: |dbox|={worst_box:.4f}px |dscore|={worst_score:.6f} maskIoU={worst_iou:.5f} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def compare(args) -> int:
    import torch

    torch.set_num_threads(args.threads)
    model = _load_rfdetr_model(args.size, args.checkpoint)
    rgb = load_rgb(args.image)
    img_h, img_w = rgb.shape[:2]
    res = model.model_config.resolution
    ok = True

    # 1) Decoder parity: rfdetr's PostProcess and ours on the SAME raw tensors (from the PyTorch model, fed with our
    #    preprocessing). Should agree to float precision; checks decode() alone.
    nchw, _ = preprocess(rgb, res, res, mean=model.means, std=model.stds)
    inner = model.model.model
    inner.eval()
    with torch.no_grad():
        raw = inner(torch.from_numpy(nchw))
        ref = model.model.postprocess(raw, target_sizes=torch.tensor([[img_h, img_w]]),
                                      score_threshold=args.threshold)[0]
    ours = decode(raw["pred_boxes"].numpy(), raw["pred_logits"].numpy(), raw["pred_masks"].numpy(), (img_h, img_w),
                  threshold=args.threshold, num_select=model.model.postprocess.num_select)
    ok &= _report("decoder vs PostProcess, same raw tensors", ours, ref["boxes"].numpy(), ref["labels"].numpy(),
                  ref["scores"].numpy(), ref["masks"][:, 0].numpy(), 0.01, 1e-5, 0.999)

    # 2) Preprocessing parity: our NumPy resize/normalise vs predict()'s torchvision path.
    import torchvision.transforms.functional as F

    t = F.to_tensor(rgb)
    t = F.resize(t, [res, res], antialias=False)
    t = F.normalize(t, model.means, model.stds)
    print(f"[preprocess] max |ours - torchvision| = {float(np.abs(t.numpy() - nchw[0]).max()):.2e}")

    # 3) End to end: ONNX + our pre/post vs model.predict(). Tolerances allow ONNX-vs-PyTorch numeric drift.
    if args.onnx:
        runner = OnnxRunner(args.onnx, args.threads)
        ours = run_image(runner, rgb, args.threshold, keep_unnamed=True)
        det = model.predict(rgb, threshold=args.threshold)
        ok &= _report("ONNX pipeline vs model.predict()", ours, det.xyxy, det.class_id, det.confidence, det.mask,
                      1.0, 2e-3, 0.97)
    print("COMPARE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", help="rfdetr ONNX export (static shape)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-dir", help="write inst_XXX_clsY.png mono8 masks + instances.json here")
    ap.add_argument("--center-crop", action="store_true",
                    help="central square of the image (e.g. 720x720 of 1280x720), proportions kept, outer columns dropped")
    ap.add_argument("--letterbox", action="store_true",
                    help="Isaac ROS letterbox: aspect kept, centred, black bands (NOT rfdetr's default)")
    ap.add_argument("--tiles", action="store_true",
                    help="overlapping square tiles of side = image height (1280x720: x 0 and 560), merged")
    ap.add_argument("--fit", choices=FITS, help="image fit (overrides --center-crop/--letterbox/--tiles)")
    ap.add_argument("--tile-iou", type=float, default=0.5, help="tiles: mask-IoU threshold of the merge")
    ap.add_argument("--tile-join-cut", action="store_true",
                    help="tiles: join two matched pieces when both are cut by a tile edge (opt-in)")
    ap.add_argument("--mask-mapping", default="direct", choices=["direct", "isaac"],
                    help="mask back to the source image: one-step logit crop+resize, or the Isaac ROS node chain")
    ap.add_argument("--pil-resize", action="store_true", help="resize like rfdetr training (PIL, antialiased)")
    ap.add_argument("--keep-unnamed", action="store_true", help="also report label slots without a class name")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--compare", action="store_true", help="check against rfdetr (needs rfdetr + torch)")
    ap.add_argument("--checkpoint", help="--compare: trained .pth; omitted = pretrained COCO weights")
    ap.add_argument("--size", default="small", choices=["nano", "small", "medium", "large"])
    args = ap.parse_args()
    if args.compare:
        return compare(args)
    if not args.onnx:
        ap.error("--onnx is required unless --compare")
    runner = OnnxRunner(args.onnx, args.threads)
    fit = args.fit or ("tiles" if args.tiles else None)
    inst = run_image(runner, load_rgb(args.image), args.threshold, args.letterbox, args.keep_unnamed,
                     args.pil_resize, args.mask_mapping, args.center_crop, fit=fit, tile_iou=args.tile_iou,
                     tile_join_cut=args.tile_join_cut)
    names = {int(k): v for k, v in runner.meta.get("class_id_to_name", {}).items()}
    for i in range(len(inst.scores)):
        print(f"{i:3d} cls={int(inst.class_ids[i]):3d} {names.get(int(inst.class_ids[i]), ''):<16s} "
              f"score={inst.scores[i]:.3f} box={[round(float(v), 1) for v in inst.boxes_xyxy[i]]} "
              f"px={int((inst.masks[i] > 0).sum())}")
    if args.out_dir:
        write_outputs(inst, args.out_dir, names)
    return 0


if __name__ == "__main__":
    sys.exit(main())
