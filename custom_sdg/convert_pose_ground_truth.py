#!/usr/bin/env python3
"""Convert the SDG `--ground_truth_dir` output (Replicator BasicWriter) into a pose test set.

Writes one `poses_NNNN.json` per frame next to the BasicWriter files:
  K (3x3, pixels), width, height, depth file (float32 metres, distance to image plane),
  instances: [{class, prim_path, instance_id, occlusion, T_cam_obj (4x4, OpenCV camera frame, metres)}]

Conventions: Replicator matrices are row-major for row vectors (p' = p @ M, translation in the last row).
The USD camera looks down -Z with +Y up; OpenCV looks down +Z with +Y down, so camera axes y and z are flipped.
The object's scale (e.g. 0.001 for a mesh in millimetres) is removed from the rotation; translations are metres.
"""
import glob
import json
import os
import sys

import numpy as np

USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def convert_frame(d, idx):
    cam = json.load(open(os.path.join(d, f"camera_params_{idx}.json")))
    w, h = cam["renderProductResolution"]
    proj = np.array(cam["cameraProjection"]).reshape(4, 4)
    view = np.array(cam["cameraViewTransform"]).reshape(4, 4)  # world -> camera, row-vector form
    fx, fy = proj[0, 0] * w / 2.0, proj[1, 1] * h / 2.0
    cx = w / 2.0 + cam["cameraApertureOffset"][0]
    cy = h / 2.0 + cam["cameraApertureOffset"][1]
    k = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

    boxes = np.load(os.path.join(d, f"bounding_box_3d_{idx}.npy"))
    labels = json.load(open(os.path.join(d, f"bounding_box_3d_labels_{idx}.json")))
    prims = json.load(open(os.path.join(d, f"bounding_box_3d_prim_paths_{idx}.json")))
    seg_map = json.load(open(os.path.join(d, f"instance_segmentation_mapping_{idx}.json")))
    prim_to_id = {path: int(i) for i, path in seg_map.items()}

    instances = []
    for row, prim in zip(boxes, prims):
        m = np.array(row["transform"], dtype=np.float64)  # local -> world, row-vector form
        t_cam = (m @ view).T  # local -> USD camera, column-vector form
        t_cam = USD_TO_OPENCV @ t_cam
        rot = t_cam[:3, :3]
        rot = rot / np.linalg.norm(rot, axis=0)  # remove the object's scale
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = rot, t_cam[:3, 3]
        instances.append({
            "class": labels[str(int(row["semanticId"]))]["class"],
            "prim_path": prim,
            "instance_id": prim_to_id.get(prim),
            "occlusion": float(row["occlusionRatio"]),
            "T_cam_obj": t.tolist(),
        })
    out = {"width": w, "height": h, "K": k, "depth": f"distance_to_image_plane_{idx}.npy",
           "rgb": f"rgb_{idx}.png", "instance_mask": f"instance_segmentation_{idx}.png", "instances": instances}
    json.dump(out, open(os.path.join(d, f"poses_{idx}.json"), "w"), indent=1)
    return len(instances)


def main():
    d = sys.argv[1]
    frames = sorted(p.rsplit("_", 1)[1].split(".")[0] for p in glob.glob(os.path.join(d, "camera_params_*.json")))
    total = sum(convert_frame(d, idx) for idx in frames)
    print(f"{len(frames)} frames, {total} instances -> {d}/poses_*.json")


if __name__ == "__main__":
    main()
