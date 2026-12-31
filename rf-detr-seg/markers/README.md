# Marker piles with RF-DETR-Seg Medium

This recipe targets the ManyForge overhead bin camera. It trains instance masks for twelve colours, each capped and uncapped, and one shared loose cap. FoundationPose consumes the masks downstream. The [reference manifest](detector.json) identifies one existing export. A fresh run has its own checksum. The current generator shades the tips differently from the original atlas. This recipe has not been repeated end to end on a clean machine.

## Use an existing export

The trained detector is on [Hugging Face](https://huggingface.co/pastoriomarco/rf-detr-seg-medium-markers), under Apache 2.0. To only use it, you don't need the rest of this recipe. Download and check it from the repository root:

```bash
MODEL_FILE="$PWD/rfdetr-seg-medium.onnx"
wget -O "$MODEL_FILE" https://huggingface.co/pastoriomarco/rf-detr-seg-medium-markers/resolve/main/rfdetr-seg-medium.onnx
expected=$(python3 -c 'import json; print(json.load(open("rf-detr-seg/markers/detector.json"))["sha256"])')
printf '%s  %s\n' "$expected" "${MODEL_FILE:?set MODEL_FILE}" | sha256sum -c -
```

For evaluation, place the verified file under `$DATA/work/medium/`, provide the evaluation set under `$DATA/holdout/coco/`, and use the CPU setup below. Skip preparation and training. For deployment alone, follow the final handoff section.

## Data lineage

The historical Isaac Sim 5.1 inputs included floating views (v1, 6,000/750/750), 4,000 training pile views (v2) and 800 held-out views (v1). The saved training configuration names `markers_crops720_v1`. Its exact crop preparation flags were unavailable. The commands below specify a fresh dataset.

The original 13-swatch atlas used barrel-coloured tips. The current 25-swatch atlas darkens the tips. Geometry uses metres with +X from back to tip. Capped and uncapped bodies share an origin 75.5 mm from the back. The loose cap is centred separately.

## Render training data

Use Bash from the repository root in an Isaac Sim environment with GPU rendering, NumPy for both the simulator and shell python3, and access to the warehouse assets. Set SIM_PY to the absolute path of Isaac Sim's Python launcher. Use a new writable directory each time. Keep OBJ, MTL and atlas together, and keep the copied atlas beside the USDs.

```bash
set -euo pipefail
export SIM_PY=/isaac-sim/python.sh
export DATA=/data/marker-experiment
mkdir -p "$DATA"/{obj,usd}
A="$PWD/custom_sdg/marker_assets"
generators=("$A"/make_*_marker.py)
test "${#generators[@]}" = 1
"$SIM_PY" "${generators[0]}" "$DATA/obj"
"$SIM_PY" "$A/obj_to_usd.py" "$DATA/obj" "$DATA/usd"
USD_DIR="$DATA/usd" OUT_ROOT="$DATA/floating" bash "$A/run_marker_sdg.sh"
mapfile -t labels < "$DATA/floating/classes_unique.txt"
test "${#labels[@]}" = 25
paths=()
for label in "${labels[@]}"; do
  test -s "$DATA/usd/$label.usda"
  paths+=("$DATA/usd/$label.usda")
done
for split in piles holdout; do
  frames=4000
  if [[ $split == holdout ]]; then frames=800; fi
  mkdir -p "$DATA/$split"
  test ! -e "$DATA/$split/coco"
  "$SIM_PY" custom_sdg/standalone_custom_sdg.py --headless True \
    --asset_paths "${paths[@]}" --object_classes "${labels[@]}" --object_scale 1 \
    --keep_asset_materials True --white_lights True --bin_piles True \
    --pile_objects 30 --pile_views 4 --width 1280 --height 720 \
    --num_frames "$frames" --data_dir "$DATA/$split/coco"
  compgen -G "$DATA/$split/coco/coco_annotations_*.json" >/dev/null
done
```

Create only the parent of each writer output. In Isaac Sim 5.1 the writer can create `coco_0001` when `coco` already exists, even if it is empty. Check the COCO annotations and RGB paths in each split. Inspect masks around caps, crossed barrels and image borders. Compare first-view masks and object layouts across splits to exclude repeated piles. The renderer exposes no seed flag. Keep all four views of any single pile together. The 30-part training piles differ from the dense simulation example. Evaluate that scene separately before relying on picks.

## Prepare crops, train and export

On the training host set DATA to the copied data root. Start in the repository root with Docker, NVIDIA Container Toolkit, access to the NGC base image and enough memory for a batch of four. The training package downloads pretrained weights on first use.

```bash
set -euo pipefail
: "${DATA:?set the absolute data root}"
image=mf-rfdetr-train:1.12.1
docker build -t "$image" rf-detr-seg
mkdir -p "$DATA/work"
mounts=(-v "$DATA:/data:ro" -v "$DATA/work:/work" -v "$PWD/rf-detr-seg:/scripts:ro")
```

For a new training run, continue in the same shell.

```bash
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void "${mounts[@]}" "$image" \
  python /scripts/prepare_square_crops.py /work/crops \
    --source /data/piles,group=4,valid=0.1 --source /data/floating \
    --source /data/holdout,to=test --categories /data/floating/classes_unique.txt \
    --size 720 --crop-train random:2 --crop-valid center --crop-test tiles
docker run --rm --runtime nvidia --ipc=host "${mounts[@]}" "$image" \
  python /scripts/train_rfdetr_seg.py --dataset /work/crops --out /work/medium \
    --size medium --resolution 720 --epochs 12 --batch 4 --grad-accum 4 \
    --group-detr 13 --lr 0.0001 --workers 8
find "$DATA/work/medium" -name '*.onnx'
```

The training script exports ONNX. To repeat only export, use the same training command with `--export-only` and the existing checkpoint directory containing `checkpoint_best_total.pth`. Check the resulting file independently. Select the static batch-one export. Keep any external tensor data next to it. Save the training configuration and ordered class list with the checkpoint.

## Evaluate and hand off

Run from the repository root in Bash. Set MODEL to the selected filename relative to the medium directory. The decoder reads the ONNX metadata with `onnx` before it starts ONNX Runtime. For CPU evaluation alone, these are the Python 3.12 packages tested on x86-64. This step requires neither the training image nor a GPU.

```bash
set -euo pipefail
: "${DATA:?set the absolute data root}"
image=mf-marker-eval:cpu
docker build -t "$image" - <<'DOCKERFILE'
FROM python:3.12-slim
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    numpy==2.5.5 pillow==13.0.0 opencv-python-headless==5.1.0.95 \
    onnx==1.24.0 onnxruntime==1.32.0 pycocotools==2.0.11
DOCKERFILE
mounts=(-v "$DATA:/data:ro" -v "$DATA/work:/work" -v "$PWD/rf-detr-seg:/scripts:ro")
```

For a quick pipeline check, add `--max-images 8` to the evaluation command. Use a split with all 25 category names in its COCO file. A single rendered pile can omit classes and the evaluator will refuse an incomplete label mapping. Remove the image limit for the full metrics.

```bash
: "${MODEL:?set the ONNX filename}"
sha256sum "$DATA/work/medium/$MODEL"
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void "$image" \
  python -c 'import onnxruntime; print(onnxruntime.__version__)'
rgb=$(find "$DATA/holdout/coco" -name 'rgb_*.png' -print -quit)
test -n "$rgb"
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void "${mounts[@]}" "$image" \
  python /scripts/decode_rfdetr_seg.py --onnx "/work/medium/$MODEL" \
    --image "/data/${rgb#"$DATA"/}" --fit tiles --threshold 0.5 --out-dir /work/masks
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void "${mounts[@]}" "$image" \
  python /scripts/eval_rfdetr_seg_on_coco.py --coco-dir /data/holdout \
    --onnx "/work/medium/$MODEL" --modes tiles --out /work/holdout.json
```

Inspect the saved masks and `instances.json` for repeated or truncated objects at the tile seam. The manifest maps zero-based detector labels to pose meshes. COCO category IDs may differ. Exclude the unnamed logit at index 25. Check mask AP, recall and false positives on the held-out piles. Inspect the label order against detector.json before using the existing mesh mapping. The reference input is float32 RGB NCHW 1×3×720×720 with the manifest normalization. Outputs are dets (1×200×4), labels (1×200×26 including background) and masks (1×200×180×180). Two 720-pixel tiles cover a 1280×720 image with 160 pixels of overlap. Use tiles and a 0.5 detection threshold for the reference deployment.

Supply the selected export as `rfdetr-seg-medium.onnx` in the operator's model directory. Record its own SHA-256 and the digests of any external tensor files. A new part requires matching synthetic labels, meshes in metres, pose frame, symmetries and grasp definitions. Recheck all of these before evaluating robot motion.

For the matching Scenario, camera setup and model paths, see the
[ManyForge marker picking guide](https://github.com/pastoriomarco/manyforge/blob/main/docs/operations/ISAAC_LITE6_PINCOPEN_BIN_PICKING.md).
