#!/usr/bin/env bash
# Marker SDG sweep: 12 colours x {capped, uncapped} + cap = 25 classes, train/val/test splits.
# Each split is one generator run with its own seed of random poses, lights and floors; the test split also writes
# pose ground truth (--ground_truth_dir) for the FoundationPose test set.
#   USD_DIR=<dir with the 25 .usda + atlas> OUT_ROOT=<dataset dir> ./run_marker_sdg.sh
set -euo pipefail
SIM_PY=${SIM_PY:-"$HOME/isaac-sim/python.sh"}
USD_DIR=${USD_DIR:?set USD_DIR}
OUT_ROOT=${OUT_ROOT:?set OUT_ROOT}
FRAMES_TRAIN=${FRAMES_TRAIN:-6000}
FRAMES_VAL=${FRAMES_VAL:-750}
FRAMES_TEST=${FRAMES_TEST:-750}
WIDTH=${WIDTH:-640}
HEIGHT=${HEIGHT:-640}
INSTANCES=${INSTANCES:-5}
DISTRACTORS=${DISTRACTORS:-warehouse}
GEN_PY="$(cd "$(dirname "$0")/.." && pwd)/standalone_custom_sdg.py"
COLOURS=(yellow orange red pink light_blue blue violet light_green dark_green brown grey black)

paths=(); classes=()
for c in "${COLOURS[@]}"; do
  for v in capped uncapped; do paths+=("$USD_DIR/${c}_${v}.usda"); classes+=("${c}_${v}"); done
done
paths+=("$USD_DIR/cap.usda"); classes+=("cap")
mkdir -p "$OUT_ROOT"
printf '%s\n' "${classes[@]}" > "$OUT_ROOT/classes_unique.txt"

run_split() {
  local split=$1 frames=$2; shift 2
  echo "== $split: $frames frames"
  "$SIM_PY" "$GEN_PY" --headless True --num_frames "$frames" --width "$WIDTH" --height "$HEIGHT" \
    --distractors "$DISTRACTORS" --data_dir "$OUT_ROOT/$split" \
    --asset_paths "${paths[@]}" --object_classes "${classes[@]}" --object_scale 1 \
    --instances_per_asset "$INSTANCES" --keep_asset_materials True --white_lights True "$@" \
    > "$OUT_ROOT/$split.log" 2>&1
  echo "   done: $(ls "$OUT_ROOT/$split"/coco_annotations_*.json 2>/dev/null | wc -l) COCO file(s)"
}
run_split train "$FRAMES_TRAIN"
run_split val "$FRAMES_VAL"
run_split test "$FRAMES_TEST" --ground_truth_dir "$OUT_ROOT/test_gt"
python3 "$(dirname "$GEN_PY")/convert_pose_ground_truth.py" "$OUT_ROOT/test_gt"
