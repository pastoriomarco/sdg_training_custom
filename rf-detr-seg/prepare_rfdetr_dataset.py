"""Lay out an SDG output (train/val/test, Replicator COCO with RLE masks) as RF-DETR's Roboflow COCO layout.

  python3 prepare_rfdetr_dataset.py <sdg_root> <out_root> [min_area_px]
<out_root>/{train,valid,test}/ hold hard links to the images and `_annotations.coco.json` with bare file names.
"""
import glob
import json
import os
import sys

SPLITS = {"train": "train", "val": "valid", "test": "test"}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    min_area = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0  # drop slivers too small to learn from
    for s_in, s_out in SPLITS.items():
        if s_in == "test" and not os.path.isdir(os.path.join(src, s_in)):
            s_in = "val"  # no test split yet: stand in the validation split (replace before final evaluation)
            print("test: missing, using the validation split as a stand-in")
        ann = glob.glob(os.path.join(src, s_in, "coco_annotations_*.json"))
        if len(ann) != 1:
            sys.exit(f"{s_in}: expected one coco_annotations_*.json, found {len(ann)}")
        coco = json.load(open(ann[0]))
        out = os.path.join(dst, s_out)
        os.makedirs(out, exist_ok=True)
        index = {os.path.basename(p): p for p in glob.glob(os.path.join(src, s_in, "**", "*.png"), recursive=True)}
        for im in coco["images"]:
            name = os.path.basename(im["file_name"])
            target = os.path.join(out, name)
            if not os.path.exists(target):
                os.link(index[name], target)
            im["file_name"] = name
        n0 = len(coco["annotations"])
        coco["annotations"] = [a for a in coco["annotations"] if a["area"] >= min_area]
        if min_area:
            print(f"{s_out}: dropped {n0 - len(coco['annotations'])} annotations under {min_area:g} px")
        json.dump(coco, open(os.path.join(out, "_annotations.coco.json"), "w"))
        print(f"{s_out}: {len(coco['images'])} images, {len(coco['annotations'])} annotations, "
              f"{len(coco['categories'])} categories")


if __name__ == "__main__":
    main()
