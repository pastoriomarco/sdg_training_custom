"""Sweep copy of an rfdetr (Roboflow COCO) dataset: train/ and test/ linked, valid/ reduced to N random images.

  python make_sweep_dataset.py /work/datasets/markers_crops720_v1 /work/datasets/markers_crops720_sweep --valid 200

Only symlinks (relative, so they resolve inside any container that mounts the common parent) and one filtered JSON.
The training subset per "epoch" is not built here: the sweep uses Lightning's limit_train_batches over the shuffled
full train split, so a short epoch never repeats images (sweep_rfdetr_train.py --epoch-images).
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--valid", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.dst, "valid"), exist_ok=True)
    for split in ("train", "test"):
        link = os.path.join(a.dst, split)
        if not os.path.lexists(link):
            os.symlink(os.path.relpath(os.path.join(a.src, split), a.dst), link)
    with open(os.path.join(a.src, "valid", "_annotations.coco.json")) as f:
        d = json.load(f)
    imgs = sorted(random.Random(a.seed).sample(d["images"], a.valid), key=lambda i: i["id"])
    keep = {i["id"] for i in imgs}
    d["images"] = imgs
    d["annotations"] = [x for x in d["annotations"] if x["image_id"] in keep]
    vdir = os.path.join(a.dst, "valid")
    for i in imgs:
        link = os.path.join(vdir, i["file_name"])
        if not os.path.lexists(link):
            os.symlink(os.path.relpath(os.path.join(a.src, "valid", i["file_name"]), vdir), link)
    with open(os.path.join(vdir, "_annotations.coco.json"), "w") as f:
        json.dump(d, f)
    print(f"valid: {len(imgs)} images, {len(d['annotations'])} annotations -> {vdir}")


if __name__ == "__main__":
    main()
