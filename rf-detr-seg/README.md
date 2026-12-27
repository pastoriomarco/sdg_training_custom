RF-DETR-Seg
===========

Training, export and decoding of RF-DETR-Seg (rfdetr 1.12.1) on the SDG marker datasets.
See the [marker pile recipe](markers/README.md) for generation, training and evaluation.

- `Dockerfile`: training image (NGC PyTorch + `rfdetr[train,onnx]`), tagged `mf-rfdetr-train:1.12.1` on Thor.
- `prepare_rfdetr_dataset.py`, `train_rfdetr_seg.py`: dataset layout and training/export.
- `prepare_square_crops.py`: square-crop dataset from one or more SDG roots ("Training on square crops", below).
- `decode_rfdetr_seg.py`: NumPy pre/post-processing for an export (stretch or Isaac ROS letterbox);
  facts in `INFERENCE_NOTES.md`. Tests: `python3 -m unittest test_decode_rfdetr_seg.py` (NumPy only).
- `eval_rfdetr_seg_on_coco.py`: COCO evaluation, stretch / letterbox / center crop / tiles ("Image fit modes").
- `fast_matcher.py`: opt-in parallel Hungarian solve for training (`--parallel-matcher`, below). Tests:
  `python -m pytest -q test_fast_matcher.py` (CPU; needs torch, scipy, rfdetr 1.12.1); timing: `bench_fast_matcher.py`.

Training options: `--parallel-matcher` and `--group-detr`
--------------------------------------------------------

Each training step matches every decoder layer, the 4 auxiliary layers and the encoder proposals (6 matcher calls for
Medium). Each call solves `group_detr x batch` assignment problems (13 x 8 = 104), each 200 queries x the image's
targets. rfdetr builds the costs on the GPU; the solve then takes one of two routes:

- CUDA (the normal case on Thor): rfdetr pads the problems to one shape and solves them with `torch_linear_assignment`'s
  Triton kernel (one single-warp GPU program per problem). The main thread waits for it.
- Off CUDA, and on the full-cartesian fallback path: SciPy `linear_sum_assignment`, one problem after another in the
  main thread.

`--parallel-matcher N` (default 0 = off) replaces both routes: one host copy of the call's cost matrices, then all
problems of the call solved with SciPy in `N` threads. SciPy releases the GIL during the solve, so the threads run in
parallel. The result is identical to rfdetr's SciPy route (`test_fast_matcher.py`, including exact ties). Against
the Triton kernel both are optimal assignments, but a near-tie can resolve the other way; the benchmark counts such
images. Measured on the laptop (x86, shared with other load): the serial SciPy solve takes about 10 ms per call
(17-28 ms when the cores are busy), 6 calls per step; 4 threads halve it (5 ms). That is at most about 60 ms of a
1.3 s Thor step, so expect a few percent, not a large gain. Whether it beats the Triton kernel on Thor depends on
that kernel's time, so measure first:

```bash
docker run --rm --runtime nvidia --ipc=host -v "$SCRIPTS":/scripts:ro -w /scripts mf-rfdetr-train:1.12.1 \
  python bench_fast_matcher.py --device cuda --masks --threads 1 4 8 12
```

Use the thread count with the best `matcher ms`; 4-8 leaves cores for the 8 data workers. If no row beats
`original`, leave the option off.

`--group-detr G` (default: rfdetr's 13) sets the number of query groups used while training. Matching work, decoder
queries and the mask head's per-query masks all scale with `G` (`G x 200` queries per image), so `G < 13` makes
every step cheaper on GPU and CPU. Caveat: this changes training dynamics, not just speed. Group DETR's extra groups
are one-to-many supervision that speeds convergence; fewer groups usually need more epochs and can reach lower
accuracy, so compare against a `G = 13` run before keeping it. Only `G <= 13` works with the pretrained weights (the
first `G` groups are loaded; more groups fail to load). Inference and export use group 0 only, so exported models
are unaffected in format.

Evaluation: stretch vs letterbox on 1280x720 images
---------------------------------------------------

The camera gives 1280x720, the model input is square (Medium: 432x432). Modes (same model, same images):

| mode | input | masks back to 1280x720 |
|---|---|---|
| `stretch` | whole image resized to 432x432 (rfdetr `predict()`) | logits resized to 1280x720 |
| `letterbox` | Isaac ROS encoder letterbox: scaled to 432x243, centred, black bands of 94 rows above and 95 below | content rows of the logit map cropped and resized to 1280x720 in one step |
| `letterbox_isaac` | as `letterbox` | the earlier YOLOv8 -> FoundationPose node chain: binary mask at 432x432, crop rows 94..336, linear resize to 1280x720, foreground > 0 (about 1 px dilation) |

Run on Thor in the training image (GPU via the default `nvidia` runtime). Mount the same host folder at `/work` as
for training, the pile dataset at `/data/markers_piles_v1` and this folder at `/scripts`:

```bash
WORK=/path/on/thor/to/rfdetr-work          # holds runs/markers_v1_medium/checkpoint_best_ema.pth
PILES=/path/on/thor/to/markers_piles_v1   # holds coco/coco_annotations_*.json and coco/Replicator/rgb_*.png
SCRIPTS=/path/on/thor/to/sdg_training_custom/rf-detr-seg

docker run --rm --runtime nvidia --ipc=host \
  -v "$WORK":/work -v "$PILES":/data/markers_piles_v1:ro -v "$SCRIPTS":/scripts:ro \
  mf-rfdetr-train:1.12.1 \
  python /scripts/eval_rfdetr_seg_on_coco.py \
    --coco-dir /data/markers_piles_v1 \
    --checkpoint /work/runs/markers_v1_medium/checkpoint_best_ema.pth --size medium \
    --modes stretch letterbox letterbox_isaac \
    --out /work/runs/markers_v1_medium/eval_piles_stretch_vs_letterbox.json \
  2>&1 | tee eval_piles_stretch_vs_letterbox.log
```

- Add `--max-images 50` for a quick first run; `--pil-resize` repeats it with the antialiased resize of rfdetr's
  training pipeline (INFERENCE_NOTES.md, "Antialias").
- `--onnx FILE` evaluates an export instead (ONNX Runtime on CPU, slow); `--oracle 432` runs without a model
  (ground truth rendered into fake outputs) to check the evaluation and to show the mask-grid ceiling of each mode.
- Output: COCO segm and bbox AP/AR, per-class AP, COCO recall at IoU 0.5 (100 detections), recall and precision at
  IoU 0.5 for scores above `--deploy-threshold` (0.5), and mean preprocess / inference / decode time per image.
  The decode time is NumPy on the CPU (most of it is resizing up to 100 masks to 1280x720), not the deployment cost.
- Model labels are mapped to dataset categories by name. The names come from the checkpoint (or the ONNX metadata).
  If the checkpoint has none, rfdetr falls back to the 80 COCO names and the run stops; pass
  `--class-names classes_unique.txt` (one name per line, label order) in that case.
- Detections for AP: score > `--score-threshold` (0.01), top `--max-dets` (100) per image.
- Annotation ids that start at 0 (Replicator's CocoMaskWriter) are shifted by +1: pycocotools' COCOeval treats a
  matched GT id of 0 as "unmatched" and would count that detection as a false positive.

Oracle check (laptop, first 20 pile images, no model): bbox AP 1.000 in every mode; segm AP 0.896 for `stretch`,
0.832 for `letterbox`, 0.724 for `letterbox_isaac`. The letterbox leaves 61 of the 108 mask-grid rows for the image
(stretch: all 108), and the node chain adds the 1 px dilation and a second interpolation.

## Image fit modes (2026-11-21)

`eval_rfdetr_seg_on_coco.py --modes ...` compares ways of feeding a 1280×720 camera image to the square network
input (rfdetr 1.12.1 trains and infers on squares only):

| Mode | Input | Trade-off |
| --- | --- | --- |
| `stretch` | whole image resized to the square (rfdetr default) | full field of view; parts squeezed 1.78× horizontally |
| `letterbox` | aspect kept, black bands top and bottom (maintainer's Isaac ROS method) | full field of view; only 243 of 432 rows hold the image |
| `letterbox_isaac` | same, masks returned through the Isaac ROS node chain | as above, plus crop/resize mask loss |
| `center_crop` | central 720×720 square resized to the input (maintainer's suggestion) | true proportions at full vertical resolution; columns 0–279 and 1000–1279 are not seen (parts there count as misses: compare recall inside the crop too) |
| `tiles` | two overlapping 720×720 squares (x 0–719 and 560–1279), each like `center_crop`, merged into the full frame | true proportions and the full field of view; 2 network runs (one batch of 2) |
| `tiles_join` | `tiles`, plus pieces cut in both tiles joined into one (`--tile-join-cut`, opt-in) | as `tiles`; for parts longer than the 160 px overlap |

The decoder CLI takes `--fit stretch|letterbox|center_crop|tiles` (older `--center-crop`, `--letterbox` still work,
`--tiles` too); boxes and masks are mapped back into the full frame. In code: `run_image(runner, rgb, thr,
fit="tiles")`, or for a ROS node `preprocess_tiles()` -> one batched run -> `decode_tiles()` (NumPy only).
`OnnxRunner` runs both tiles in one call if the export has a dynamic batch (`dynamic_batch=True`) or a static batch
of 2, else one run per tile.

Tiles (`decode_rfdetr_seg.tile_rects`): side = image height, the fewest tiles whose neighbours overlap by at least
10 % of the side, first and last on the image borders (1280×720: x0 = 0, 560; 1920×1080: x0 = 0, 840). Merge
(`merge_tiles`): per class, greedy NMS across tiles only (detections of one tile never suppress each other, as in the
single-crop modes); candidates whose box does not touch an inner tile side go first, then higher score; a candidate
is dropped if a kept detection of another tile has mask IoU > `--tile-iou` (0.5) with it, the IoU being taken over
the region both tiles see (inside the overlap a part cut by tile A's edge matches tile B's whole mask, while over the
full frame it would not). `join_cut` (off by default): when both are cut by a tile side, keep their union.

Oracle check (no model, ground truth rendered into fake outputs, first 20 pile test frames, 432):

| | stretch | letterbox | letterbox_isaac | center_crop | tiles | tiles_join |
| --- | --- | --- | --- | --- | --- | --- |
| segm AP | 0.896 | 0.832 | 0.726 | 0.679 | 0.885 | 0.945 |
| segm AP_small | 0.353 | 0.081 | 0.116 | 0.298 | 0.519 | 0.519 |
| bbox AP | 1.000 | 1.000 | 1.000 | 0.683 | 0.910 | 0.987 |
| segm recall@0.5, score > 0.5 | 0.991 | 0.982 | 0.982 | 0.863 | 0.982 | 0.989 |

The oracle gives a part cut by a crop the box and mask of its visible piece, as a model would. `tiles` loses 13 of
555 parts that are longer than the 160 px overlap (cut in both tiles, one piece kept); `tiles_join` recovers 11 of
them. The rest are 1–4 px slivers at a tile edge that the mask grid cannot render, and occluded parts whose visible
pieces lie in different tiles. Mask grid at 432: 720/108 = 6.7 source px per cell in a tile vs 11.9 × 6.7 px for
stretch, hence the better small-part masks.

### Training on square crops

`prepare_square_crops.py` builds the Roboflow layout from one or more SDG roots, cropping squares of side = image
height: `--crop-train random:2` (2 distinct random squares per image, seeded), `--crop-valid center`, `--crop-test
tiles`, or `none`. Masks are cropped exactly (RLE decode, crop, re-encode); an instance keeping less than
`--min-visible` (0.25) of its area or under `--min-area` (16) px is dropped. Categories are matched by name;
`group=4` keeps the 4 views of one SDG pile in one split. Square 640×640 images (floating set) give one crop, the
whole image (hard-linked). `--size N` stores every crop at N×N (`0` = native, and a crop already N wide is never
resampled; smaller images are upscaled, or skipped with `--smaller skip`). rfdetr's training pipeline resizes to its
multi-scale sizes on load regardless, so `--size` sets the resampling method and the disk/loader cost, not the
training resolution; that is `train_rfdetr_seg.py --resolution`. The prepare tool runs in the training image (it
has pycocotools and Pillow), CPU only. Tests: `python3 -m unittest test_prepare_square_crops.py` (needs pycocotools).

```bash
PILES2=/path/on/thor/to/markers_piles_train_v2   # coco/coco_annotations_*.json, 4000 frames, pile_views 4
FLOAT=/path/on/thor/to/markers_v1                # train/ val/ test/ (640x640, with distractors)
PILES1=/path/on/thor/to/markers_piles_v1         # the pile TEST set (coco/)
WORK=/path/on/thor/to/rfdetr-work
SCRIPTS=/path/on/thor/to/sdg_training_custom/rf-detr-seg

# (a) dataset: piles v2 random:2 for train, 10 % of the piles (whole piles) to valid as centre crops; floating v1
#     train/val/test as they are; the pile test set as rfdetr's test split (tiles, never trained on). CPU only.
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void \
  -v "$PILES2":/data/piles2:ro -v "$FLOAT":/data/floating:ro -v "$PILES1":/data/piles1:ro \
  -v "$WORK":/work -v "$SCRIPTS":/scripts:ro mf-rfdetr-train:1.12.1 \
  python /scripts/prepare_square_crops.py /work/datasets/markers_crops_v1 \
    --source /data/piles2,group=4,valid=0.1 --source /data/floating --source /data/piles1,to=test \
    --categories /data/floating/classes_unique.txt \
    --crop-train random:2 --crop-valid center --crop-test tiles --workers 8 \
  2>&1 | tee markers_crops_v1_prepare.log

# (b) train (Medium, default resolution 432); the --resolution 720 run below uses the same dataset
docker run --rm --runtime nvidia --ipc=host -v "$WORK":/work -v "$SCRIPTS":/scripts:ro mf-rfdetr-train:1.12.1 \
  python /scripts/train_rfdetr_seg.py --dataset /work/datasets/markers_crops_v1 \
    --out /work/runs/markers_crops_medium_432 --size medium --epochs 40 --batch 8 --grad-accum 2 \
  2>&1 | tee markers_crops_medium_432.log

# (c) evaluate all modes on the pile test set, also scored inside the central square
docker run --rm --runtime nvidia --ipc=host \
  -v "$WORK":/work -v "$PILES1":/data/markers_piles_v1:ro -v "$SCRIPTS":/scripts:ro mf-rfdetr-train:1.12.1 \
  python /scripts/eval_rfdetr_seg_on_coco.py --coco-dir /data/markers_piles_v1 \
    --checkpoint /work/runs/markers_crops_medium_432/checkpoint_best_ema.pth --size medium \
    --modes stretch letterbox letterbox_isaac center_crop tiles tiles_join --inside-crop \
    --out /work/runs/markers_crops_medium_432/eval_piles_modes.json \
  2>&1 | tee eval_piles_modes_432.log
```

Notes: `--crop-test tiles` on the floating test set gives one crop per image (square). Adjust the pile/floating
balance with `weight=` on a source (train split only, e.g. `/data/floating,weight=0.5`). The 432 checkpoint trained on
the old stretch dataset can be evaluated with the same (c) command for a before/after comparison.

### Network input size: 432 vs 648 vs 720 (native)

The input size is a training choice (`train_rfdetr_seg.py --resolution N`, passed to the `RFDETRSeg*` constructor);
the checkpoint, its export and the evaluation follow it (`from_checkpoint` restores the resolution, the ONNX input
is N×N). rfdetr accepts N divisible by `patch_size * num_windows` = 12 × 2 = 24 for every Seg size (`detr.py:521-527`,
backbone assert `models/backbone/dinov2.py:278-280`): 432 = 18 × 24, 648 = 27 × 24, 720 = 30 × 24. With
`resolution` given, the positional-embedding grid becomes N // 12 (36 -> 60 at 720, `config.py:755-787`) and the
pretrained embeddings are bicubic-interpolated to it when the weights load (`models/weights.py:256-300, :642`).
At 720 a 720×720 tile enters the network unresampled (`preprocess_crop` skips the resize; laptop NumPy: 29 ms for
both tiles vs 85 ms at 432) and the mask grid is 180×180 = 4 source px per cell (432: 108×108, 6.7 px). Network cost
grows with the token count, (720/432)² ≈ 2.8× (measure on Thor). The NumPy decode is set by the output, not the
grid: every kept mask is resized to 720×720 inside its tile and pasted into a 1280×720 frame, about 7–10 ms per
detection on the laptop at every size (the ROS node should resize on the GPU or only inside each box).

Oracle at 720 (same 20 frames; the ceiling the mask grid allows): segm AP stretch 0.972, center_crop 0.709, tiles
0.923, tiles_join 0.980; segm AP75 0.991 / 0.720 / 0.923 / 0.985; segm AP_small 0.616 / 0.422 / 0.705 / 0.705
(432: 0.353 / 0.298 / 0.519 / 0.519).

Comparison to run on Thor: train the same cropped dataset at 432 and at 720, evaluate both with (c), compare segm
AP75, segm AP_small / AR_small and recall at score > 0.5 on the pile test set (and inside-crop), plus the
inference ms per image:

```bash
docker run --rm --runtime nvidia --ipc=host -v "$WORK":/work -v "$SCRIPTS":/scripts:ro mf-rfdetr-train:1.12.1 \
  python /scripts/train_rfdetr_seg.py --dataset /work/datasets/markers_crops_v1 \
    --out /work/runs/markers_crops_medium_720 --size medium --resolution 720 --epochs 40 --batch 4 --grad-accum 4 \
  2>&1 | tee markers_crops_medium_720.log
```

(batch 4 x grad-accum 4 keeps the effective batch of 16; 720 has 2.8× the tokens, so check memory first.) Then (c) with
`markers_crops_medium_720`. 648 the same way with `--resolution 648`. The dataset needs no change: crops are stored at
720 (native), and the floating set's 640×640 images are upsampled by rfdetr's loader at 720 (or build a variant with
`--size 720 --smaller skip` to leave them out).
