# RF-DETR-Seg inference facts (rfdetr 1.12.1)

Facts for running an `RFDETRSeg*` export through TensorRT and decoding it into per-instance
`{box, class_id, score, full-resolution mono8 mask}` for Isaac ROS FoundationPose.
Reference implementation: `decode_rfdetr_seg.py` (next to this file).

Citations are `file:line` inside the rfdetr 1.12.1 wheel (`src/rfdetr/...`).
**[V]** = verified on 2026-11-21 by exporting the pretrained `RFDETRSegSmall` on laptop CPU
(torch 2.15 CPU, onnx 1.23.2, onnxruntime 1.32.0) and running `decode_rfdetr_seg.py --compare`.
**[S]** = read from source only.

## 1. Export

- `model.export(output_dir=...)` defaults: ONNX, opset 17 (`export/_onnx/exporter.py:46`), batch 1, no dynamic axes
  (`detr.py:2072-2096`; `export/prepare.py:406-408` names axis 0 "batch" only if `dynamic_batch=True`). Spatial
  shape defaults to `(resolution, resolution)` (`export/prepare.py:184-192`). [V]
- File name is the variant name, e.g. `<output_dir>/rfdetr-seg-small.onnx`, not `inference_model.onnx`
  (`detr.py:2466`, `export/_onnx/exporter.py:151-161`). [V]
- A non-square `shape=(H, W)` is allowed if both are divisible by `patch_size * num_windows` (24 for Seg Small)
  (`export/prepare.py:179-193`); the DINOv2 position embeddings are frozen to that shape before tracing
  (`export/prepare.py:376-383`). [S]
- The export embeds a JSON contract in ONNX `metadata_props["rfdetr_inference"]` (`export/_runtime/metadata.py:36-75`):
  input shape, mean/std, class names, `class_id_to_name`, `num_select`, box format. The decoder reads it. [V]

## 2. Graph interface (static export) [V]

| name | dtype | shape (Seg Small) | meaning |
|---|---|---|---|
| `input` | float32 | `[1, 3, 384, 384]` | NCHW, RGB, normalised (section 3) |
| `dets` | float32 | `[1, Q, 4]` = `[1, 100, 4]` | box per query, `cx, cy, w, h`, normalised to the **network input** |
| `labels` | float32 | `[1, Q, C+1]` = `[1, 100, 91]` pretrained; **`[1, 100, 26]` for our 25 classes** | raw class logits |
| `masks` | float32 | `[1, Q, H/4, W/4]` = `[1, 100, 96, 96]` | mask logits over the whole network input |

- Names: `export/prepare.py:296-297` (`["dets","labels","masks"]`), `:404` (`"input"`). Tuple order comes from
  `LWDETR.forward_export` (`models/lwdetr.py:664-760`): `(outputs_coord, outputs_class, outputs_masks)`.
- Q = `num_queries` per size (`config.py:1106-1199`): Nano 100 @312, **Small 100 @384**, Medium 200 @432,
  Large 200 @504, XLarge 300 @624, 2XLarge 300 @768. `num_select` equals Q for every Seg size.
- Boxes: `bbox_reparam` path `cxcy = delta*ref_wh + ref_cxcy`, `wh = exp(delta)*ref_wh` (`models/lwdetr.py:698-702`),
  i.e. normalised but **not** clamped to [0, 1]; the postprocess clamps after scaling (`models/postprocess.py:213-219`).
- Masks: features are bilinearly resized to `(H // 4, W // 4)` (`mask_downsample_ratio = 4`, `config.py:741`;
  `models/heads/segmentation.py:416-421`), then `mask = query_feat @ spatial_feat + bias`
  (`models/heads/segmentation.py:427-435`). One mask per query, all Q emitted.
- Op mix of the Seg Small graph includes `GridSample` (4), `TopK` (1), `Resize` (1), `LayerNormalization`, `Erf`:
  all supported by TensorRT 10 at opset 17.

## 3. Preprocessing (what the Isaac ROS encoder must reproduce)

- RGB order; uint8 / 255; **resize the whole image to H x W, aspect ratio NOT kept (stretch, no letterbox)**;
  bilinear, half-pixel centres; then `(x - mean) / std` with ImageNet mean `[0.485, 0.456, 0.406]`,
  std `[0.229, 0.224, 0.225]`.
  - `predict()`: `F.resize(t, resize_to, antialias=antialias)` then `sub_(mean).div_(std)` (`_prediction/core.py:1217-1227`);
    mean/std `detr.py:692-693`; `antialias=False` default (`detr.py:3157`).
  - Export helper does the same (`export/_runtime/preprocess.py:205-215`); the metadata records
    `resize_antialias: false` (`export/_runtime/metadata.py:65`). [V]
  - Resize then normalise or normalise then resize give the same result (both linear, weights sum to 1), so an
    encoder that normalises after resizing is fine.
- Our NumPy preprocessing matches torchvision's to 1.25e-4 (normalised units) [V].

### Antialias (open question, measurable)

Our `Dockerfile` installs `rfdetr[train,onnx]`, **not** `rfdetr[augment]`. Without Albumentations, the training and
validation pipeline resizes PIL images with `functional.resize(..., antialias=True)`, which on PIL input is always
antialiased (`datasets/_torchvision.py:392-403`; warning text `datasets/coco.py:1194-1201`). The `predict()`
docstring says such checkpoints should be predicted with `antialias=True` (`detr.py:3197-3208`), while `predict()`,
the export metadata and the export runtime helpers all default to `False`. Downscaling 1280x720 -> 384x384 makes
this visible. `decode_rfdetr_seg.py --pil-resize` reproduces the training resize; compare val mAP / mask IoU with and
without it on Thor, and pick the encoder resize that matches. (On the pretrained model and the test image both gave
the same 4 detections with scores within 0.03.)

### Aspect ratio (decision needed)

The SDG images are 640x640, the D405 gives 1280x720. Stretching 1280x720 to 384x384 squeezes objects horizontally by
1.78x relative to training. Options, all supported by the decoder:
1. Stretch to 384x384 (rfdetr's own behaviour; aspect distortion vs. training data).
2. Export a non-square model, e.g. `model.export(shape=(384, 672))` (both divisible by 24): 1280x720 maps to 672x384
   with ~1.5 % aspect error, object scale 0.525 vs 0.6 in training. Masks come out `[1, Q, 96, 168]`. [S]
3. Letterbox to 384x384 (aspect kept, objects at 0.3 scale, black bands never seen in training), exactly as the
   earlier YOLOv8 -> FoundationPose pipelines did it (section 7). Decoder: `--letterbox`, `Placement.letterbox(...)`,
   mask mapping `direct` or `isaac`. Compare with option 1 on the pile test set: `eval_rfdetr_seg_on_coco.py`
   (README.md). [V, mapping: unit tests]
4. Render the SDG at 1280x720 (camera-matched) and keep option 2.
5. Square tiles (2026-11-21): train on square crops of side = image height (`prepare_square_crops.py`), infer on
   overlapping square tiles (1280x720: x 0..719 and 560..1279), each preprocessed like a centre crop and decoded
   with `Placement(crop=tile)` into the full frame, then merged across tiles (`decode_tiles`, `merge_tiles`; README.md
   "Image fit modes"). True proportions, full field of view, 2 network runs per frame (one batch of 2 when the
   export has batch 2: `model.export(batch_size=2)` or `dynamic_batch=True` (`detr.py:2080-2081`); else 2 runs). At
   `--resolution 720` the tile enters the network unresampled (720 = 30 x 24, valid for every Seg size).
Measure on real D405 frames before choosing.

## 4. Postprocessing (rfdetr's own)

`PostProcess.forward` + `_postprocess_masks` (`models/postprocess.py:47-321`), mirrored by
`export/_runtime/decode.py:54-143`:
1. **Sigmoid per class**, not softmax (`models/postprocess.py:142`; `export/_topk.py:8-14`).
2. Flatten `(Q, C+1)` to `Q*(C+1)` pairs, stable descending sort, take top `num_select` (=Q for Seg), *then*
   keep `score > threshold` (`models/postprocess.py:143-152, 269-275`). One query can yield several detections
   (different classes); gather boxes/masks by query index, never by boolean mask. Ties: lower flat index first.
3. `query = idx // (C+1)`, `label = idx % (C+1)` (`models/postprocess.py:151-152`).
4. Boxes: cxcywh -> xyxy (w/h clamped >= 0, `utilities/box_ops.py:29-35`), times `[W, H, W, H]` of the **original**
   image, clamped to the image (`models/postprocess.py:213-219`). Because the input was stretched, normalised
   coordinates map directly to the original image.
5. Masks: selected query's `[96, 96]` logits -> `F.interpolate(size=(orig_h, orig_w), mode="bilinear",
   align_corners=False)` -> `> 0.0` (`models/postprocess.py:279-318`). Directly to the original size, no
   intermediate 384x384 step; no sigmoid needed (logit > 0 <=> prob > 0.5).
6. `predict()` threshold default 0.5 (`detr.py:3152`), applied as `score > threshold`.

## 5. Class ids

- Our training layout is Roboflow COCO (`train/valid/test/_annotations.coco.json`, written by
  `prepare_rfdetr_dataset.py`), built with `remap_category_ids=True` (`datasets/coco.py:1699-1700, 1724-1725`):
  categories are sorted by id and enumerated, `label = rank` (`datasets/coco.py:731-748`, sort at `:149-155`).
  Our SDG categories are ids 1..25 without supercategory (`custom_sdg/standalone_custom_sdg.py:1373-1377`), so
  `filter_parent_categories` keeps all of them (`datasets/coco.py:156-163`).
  **=> model `class_id` k (0..24) = COCO category id k+1.** [S]
- Head width is `num_classes + 1` (`detr.py:1183`); for 25 classes `labels` has 26 slots, **slot 25 is the untrained
  "no-object" slot**. There is no background slot 0 (that is only the legacy keypoint layout).
  `predict()` with a float threshold does not drop it (`_prediction/thresholds.py:345` drops it only for
  `ClassThresholds`); its score is normally ~0. The decoder drops every slot that has no entry in the export's
  `class_id_to_name` (fine-tuned: `dict(enumerate(class_names))`, `utilities/class_names.py:71`), i.e. slot 25.
- Pretrained COCO checkpoints are different (sparse ids, slot k = COCO id k, 91 slots); irrelevant for us.

## 6. TensorRT

rfdetr's own TensorRT export is a plain build of the same ONNX with an FP16 flag (`export/_tensorrt/exporter.py:1291`,
`:1680` `CreateConfig(fp16=fp16, ...)`), no per-layer precision overrides.

Static export, TensorRT 10.x (weakly typed):

```
trtexec --onnx=rfdetr-seg-small.onnx --saveEngine=rfdetr-seg-small.plan --fp16
```

No `--shapes`/`--minShapes` needed (all dims static); add `--shapes=input:1x3x384x384` only as a self-check.
Build on the target (Thor) with the same TensorRT as Isaac ROS uses; engines are not portable.
TensorRT >= 11 is strongly typed and has no FP16 builder flag; precision comes from the graph, so cast the ONNX to
FP16 with FP32 I/O first (rfdetr does this in `export/_tensorrt/exporter.py:112-119, 598-651`), or call
`model.export(format="tensorrt")` on the target. Check which TensorRT JetPack 7.2.1 / Isaac ROS 5 ships.
Isaac ROS `TensorRTNode` can also build the engine itself from the ONNX (`model_file_path` + `engine_file_path`).

Isaac ROS wiring: encoder output tensor -> TensorRTNode `input_binding_names: ["input"]`,
`output_binding_names: ["dets", "labels", "masks"]`; our decoder node consumes those three tensors plus the original
image size.

## 7. Isaac ROS DNN image encoder: the earlier letterbox pipeline

Read from Isaac ROS 3.2/4.x source (GXF tensor_ops; the Isaac ROS 5 CV-CUDA ResizeNode is not read). The maintainer's
YOLOv8 -> FoundationPose launch (`isaac_ros_custom_bringup/isaac_ros_3/launch/yolov8_foundationpose_realsense*.launch.py`,
fixed in commit cb7bc38 "fix image proportions", 2025-09-12) does:
- Encoder `dnn_image_encoder.launch.py` with `keep_aspect_ratio: True`, network 640x640, mean 0 / std 1. Its
  ResizeNode calls GXF Resize with keep_aspect_ratio: the frame is filled with 0 (black), the image is resized
  (NPP linear) into the centred rectangle `int(720/1280*640)=360` rows at row `(640-360)//2=140`
  (`GeometryTransforms.cpp:45-55, 295-308`). Then /255 and mean/std, so the bands hold `(0-mean)/std`.
- Detection2DToMask draws the chosen box as a filled 640x640 mono8 rectangle; CropNode (BBOX) cuts rows 140..499;
  ResizeNode (`keep_aspect_ratio: False`, linear) scales 640x360 -> 1280x720; FoundationPose uses mask > 0 with the
  ORIGINAL rgb/camera_info (the crop/resize camera_info outputs are not consumed). Boxes: x*2, (y-140)*2.
- For RF-DETR-Seg Medium (432): content 432x243 at row 94 (bands 94 above, 95 below); Small (384): 384x216 at row 84.
  `decode_rfdetr_seg.py` reproduces this (`isaac_letterbox_rect`, black normalised bands, `mask_mapping="isaac"`).
- Open for Isaac ROS 5: its port (`isaac_ros_5/launch/...isaac_sim.launch.py:51-62`) assumes CV-CUDA rounds the
  content size up to even (243 -> 244 at 432; 360 and 216 are already even). Check against the 5.0 source before
  deploying at 432, or pick a size whose content height is even.
- Resize kernel: NPP `nppiResizeSqrPixel` linear for the encoder; antialias on downscale and exact sample positions
  not verified ("Antialias" above).

## 8. Verified results [V]

Pretrained `RFDETRSegSmall`, COCO image 000000039769 resized to 1280x720, CPU:
- Decoder vs rfdetr `PostProcess` on identical raw tensors: same count, classes and order, box diff 0.0 px,
  score diff 0, mask IoU 1.0 (thresholds 0.5 and 0.1, 4 and 16 detections).
- ONNX + our pre/post vs `model.predict()`: same count/classes/order; worst box diff 0.0018 px, score diff 7e-5,
  mask IoU >= 0.9997. Also at native 640x480.
- NumPy decode cost ~7-10 ms per instance at 1280x720 on CPU (mask upsampling dominates); the ROS node should do the
  mask resize on GPU or only inside each box when many instances are expected.

## 9. Open questions

1. Antialias: does the Thor-trained checkpoint score better with PIL/antialiased resize (`--pil-resize`)? Decide
   encoder resize from that.
2. Aspect: stretch vs non-square export vs letterbox vs tiles for 1280x720 (section 3); for tiles also the input
   size (432 vs 720) and whether to enable `join_cut` (parts longer than the tile overlap).
3. Isaac ROS 5 encoder: stretch (`keep_aspect_ratio: False`) or letterbox content size (243 vs 244 at 432)? resize
   kernel? (section 7).
4. TensorRT version on JetPack 7.2.1 (`--fp16` vs strongly typed FP16 cast). Check FP16 mask parity with a
   TensorRT run of `--compare` on Thor (the script compares ONNX Runtime today; adding an engine runner is small).
5. Threshold for FoundationPose (0.5 default); whether to drop masks with tiny pixel counts.
