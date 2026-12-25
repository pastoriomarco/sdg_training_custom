# Training sweep results (Thor, 720 crops, val = full 806-image valid, pile = 100 images of markers_piles_v1)

## Training configs

| config | img/s | min/epoch | val segm mAP50:95 @ train minutes | pile segm AP stretch | pile tiles_join | peak GPU mem | note |
|---|---|---|---|---|---|---|---|
| RF-DETR-Seg Medium g13 q200 (baseline, earlier full run) | 2.5 | 42 | 0.401 @ 42, 0.478 @ 84, 0.514 @ 126, 0.537 @ 168, 0.6 @ 504 | 0.89 | 0.919 | 18.6 alloc / 31 reserved | profile 0.63 it/s; probe 2.69 img/s |
| RF-DETR-Seg Medium g3 q200 (earlier stopped run + profile) | 4.5 | 25 | 0.327 @ 25 | - | - | 10.5 / 13.2 | 1.8x faster per image, worse per minute at epoch 1 (0.327@25 vs g13 ~0.3-0.4 interpolated) |
| RF-DETR-Seg Medium g3 + mask_point_sample_ratio 48 + 12 workers | 4.8 | - | - | - | - | - | stopped before epoch 1 val: ~1.2 vs 1.13 it/s, no worthwhile gain |
| RF-DETR-Seg Small g13 q100 (rfdetr defaults) | 3.4 | 32.2 | 0.316 @ 32.2 | - | - | - | stopped: 100-query cap (crops up to 125 parts) |
| RF-DETR-Seg Nano g13 q200 (100 pretrained query slots duplicated) | 3.1 | 35 | - | - | - | - | stopped at ~10 min: only 1.24x Medium |
| RTMDet-Ins-s (mmdet 3.3.0, COCO-pretrained, bs16, AdamW 2.5e-4, 720 padded to 736) | 6.6 | 16.3 | 0.046 @ 15.9, 0.155 @ 32.6 | - (keep_ratio 0.347) | 0.347 | ~22 (mmengine log) / 79.7 reserved, MemAvailable down to 6.5 GB | 2.6x faster per image, far behind per minute; stretch mode segm 0.000 = my mask-mapping bug (bbox 0.296) |

## Speed probes, RF-DETR-Seg Medium g13 @720

| probe | img/s | peak alloc GB | note |
|---|---|---|---|
| eager b4 x accum4 (baseline) | 2.69 | 20.1 |  |
| eager b8 x accum2 | 2.68 | 37.9 | no change -> GPU-bound |
| compile=True | - | - | Inductor CantSplit in dynamic backward after ~24 min compiling |
| compile=True + multi_scale off | - | - | same CantSplit after ~23 min (seg forces dynamic=True) |
| cuda_graphs=True | - | - | refused by rfdetr 1.12.1 for segmentation |

## Zero-shot / class-agnostic (100 pile images, all classes merged)

| model | segm AP | AP50 | ms/image |
|---|---|---|---|
| SAM 2.1 hiera tiny AMG (32x32 points) | 0.204 | 0.331 | 2767 |
| SAM 2.1 hiera small AMG | 0.21 | 0.344 | 2831 |
| RF-DETR-Seg Medium g13 baseline, stretch | 0.901 | 0.986 | 60 |
| RF-DETR-Seg Medium g13 baseline, tiles_join | 0.934 | 0.979 | 109 |
