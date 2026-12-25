#!/usr/bin/env python3
"""Tests for prepare_square_crops.py (NumPy + pycocotools + Pillow, no rfdetr).

  python3 -m unittest test_prepare_square_crops.py
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_square_crops as p  # noqa: E402

try:
    from pycocotools import mask as mask_utils
except ImportError:  # pragma: no cover
    mask_utils = None


def uncompressed_rle(mask: np.ndarray) -> dict:
    """Replicator-style RLE: {"size": [H, W], "counts": [int, ...]} column-major, starting with a background run."""
    flat = mask.astype(np.uint8).flatten(order="F")
    counts, cur, run = [], 0, 0
    for v in flat:
        if v == cur:
            run += 1
        else:
            counts.append(run)
            cur, run = v, 1
    counts.append(run)
    return {"size": list(mask.shape), "counts": counts}


@unittest.skipIf(mask_utils is None, "needs pycocotools")
class Masks(unittest.TestCase):
    def test_rle_crop_round_trip(self):
        rng = np.random.default_rng(3)
        m = np.zeros((72, 128), np.uint8)
        m[10:60, 30:100] = rng.integers(0, 2, (50, 70))  # ragged blob
        dec = p.decode_segmentation(uncompressed_rle(m), 72, 128)
        np.testing.assert_array_equal(dec, m)
        for rect in ((0, 0, 72, 72), (56, 0, 72, 72), (20, 0, 72, 72)):
            kept, _ = p.crop_instances([dec], rect, 0, 0)
            x0, y0, w, h = rect
            np.testing.assert_array_equal(kept[0][1], m[y0:y0 + h, x0:x0 + w])
            rle = p.encode_mask(kept[0][1])
            self.assertIsInstance(rle["counts"], str)
            self.assertEqual(rle["size"], [72, 72])
            np.testing.assert_array_equal(mask_utils.decode(rle), m[y0:y0 + h, x0:x0 + w])
            ref = m[y0:y0 + h, x0:x0 + w]
            self.assertEqual(p.mask_bbox(kept[0][1]), list(map(float, mask_utils.toBbox(rle))))
            self.assertEqual(int(np.count_nonzero(ref)), int(mask_utils.area(rle)))
        # compressed input and polygons decode too
        np.testing.assert_array_equal(p.decode_segmentation(p.encode_mask(m), 72, 128), m)
        poly = p.decode_segmentation([[10, 10, 40, 10, 40, 30, 10, 30]], 72, 128)
        self.assertTrue(poly[15:25, 15:35].all() and not poly[40:].any())

    def test_drop_rules(self):
        m = np.zeros((10, 100), np.uint8)
        m[0:2, 0:50] = 1  # 100 px, x 0..49
        rects = {"80%": (10, 0, 40, 10), "30%": (35, 0, 40, 10), "20%": (40, 0, 40, 10), "none": (60, 0, 40, 10)}
        kept, st = p.crop_instances([m], rects["80%"], 16, 0.25)
        self.assertEqual((len(kept), st.kept), (1, 1))
        kept, st = p.crop_instances([m], rects["30%"], 16, 0.25)
        self.assertEqual((len(kept), st.dropped_visible), (1, 0))  # 30 px, 30 % >= 25 %
        kept, st = p.crop_instances([m], rects["20%"], 16, 0.25)
        self.assertEqual((len(kept), st.dropped_visible, st.dropped_area), (0, 1, 0))  # 20 px but 20 % < 25 %
        kept, st = p.crop_instances([m], rects["20%"], 25, 0.1)
        self.assertEqual((len(kept), st.dropped_area), (0, 1))  # 20 px < 25 px
        kept, st = p.crop_instances([m], rects["none"], 16, 0.25)
        self.assertEqual((len(kept), st.kept, st.dropped_area, st.dropped_visible), (0, 0, 0, 0))  # not in crop

    def test_crop_rects(self):
        self.assertEqual(p.crop_rects("none", 1280, 720), [(0, 0, 1280, 720)])
        self.assertEqual(p.crop_rects("center", 1280, 720), [(280, 0, 720, 720)])
        self.assertEqual(p.crop_rects("tiles", 1280, 720), [(0, 0, 720, 720), (560, 0, 720, 720)])
        r = p.crop_rects("random:3", 1280, 720, np.random.default_rng(0))
        self.assertEqual(r, p.crop_rects("random:3", 1280, 720, np.random.default_rng(0)))  # seeded
        self.assertTrue(all(0 <= x <= 560 and y == 0 and w == h == 720 for x, y, w, h in r))
        self.assertEqual(p.crop_rects("random:2", 640, 640, np.random.default_rng(0)), [(0, 0, 640, 640)])
        with self.assertRaises(ValueError):
            p.parse_crop_mode("random:0")


class Splits(unittest.TestCase):
    def test_no_pile_leakage(self):
        images = [{"id": i, "file_name": f"Replicator/rgb_World-BinPile-Camera_ab.{i:04d}.png"} for i in range(400)]
        where = p.assign_splits(images, "train", 0.1, 0.1, 4, [0, 1])
        for g in range(100):
            self.assertEqual(len({where[i] for i in range(4 * g, 4 * g + 4)}), 1, f"pile {g} split across splits")
        counts = {s: sum(v == s for v in where.values()) for s in ("train", "valid", "test")}
        self.assertEqual(counts, {"train": 320, "valid": 40, "test": 40})
        self.assertEqual(where, p.assign_splits(images, "train", 0.1, 0.1, 4, [0, 1]))  # deterministic

    def test_weighted_copies(self):
        rng = np.random.default_rng(0)
        self.assertEqual(int(p.weighted_copies(100, 0.5, rng).sum()), 50)
        c = p.weighted_copies(100, 2.25, rng)
        self.assertEqual((int(c.sum()), int(c.min()), int(c.max())), (225, 2, 3))

    def test_parse_source(self):
        s = p.parse_source("/x/piles/coco,group=4,valid=0.1,weight=2,crop=tiles")
        self.assertEqual((s.path, s.group, s.valid, s.weight, s.crop, s.to), ("/x/piles/coco", 4, 0.1, 2.0, "tiles",
                                                                             "train"))
        for bad in ("/x,valid=0.6,test=0.5", "/x,foo=1", "/x,to=val", "/x,crop=random"):
            with self.assertRaises(ValueError):
                p.parse_source(bad)


@unittest.skipIf(mask_utils is None, "needs pycocotools")
class EndToEnd(unittest.TestCase):
    """Two fake SDG sources with different category ids for the same names -> one dataset."""

    W, H = 128, 72

    @staticmethod
    def _load(out, split):
        with open(os.path.join(out, split, "_annotations.coco.json")) as fh:
            return json.load(fh)

    def _write_source(self, folder, split_dirs, cats, frames, file_tag):
        from PIL import Image

        for sd in split_dirs:
            d = os.path.join(folder, sd)
            os.makedirs(os.path.join(d, "Replicator"), exist_ok=True)
            images, anns = [], []
            for f in range(frames):
                rgb = np.full((self.H, self.W, 3), f * 10 % 255, np.uint8)
                name = f"Replicator/rgb_{file_tag}.{f:04d}.png"
                Image.fromarray(rgb).save(os.path.join(d, name))
                images.append({"id": f, "file_name": name, "width": self.W, "height": self.H})
                # the instance of category NAME n sits in a column band that identifies the name
                for cid, n in cats.items():
                    m = np.zeros((self.H, self.W), np.uint8)
                    x0 = {"alpha": 4, "beta": 60, "gamma": 100}[n]
                    m[20:40, x0:x0 + 20] = 1
                    anns.append({"id": len(anns), "image_id": f, "category_id": cid, "iscrowd": 0,
                                 "bbox": [x0, 20, 20, 20], "area": 400.0, "segmentation": uncompressed_rle(m)})
            with open(os.path.join(d, f"coco_annotations_{file_tag}.json"), "w") as fh:
                json.dump({"images": images, "annotations": anns,
                           "categories": [{"id": k, "name": v} for k, v in cats.items()]}, fh)

    def test_two_sources(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            floating = os.path.join(tmp, "floating")
            piles = os.path.join(tmp, "piles")
            self._write_source(floating, ["train", "val", "test"], {1: "alpha", 2: "beta"}, 3, "flt")
            self._write_source(piles, ["coco"], {1: "beta", 2: "gamma", 3: "alpha"}, 16, "pile")
            out = os.path.join(tmp, "out")
            rc = p.main([out, "--source", floating, "--source", f"{piles},group=4,valid=0.25,weight=1",
                         "--crop-train", "none", "--crop-valid", "none", "--crop-test", "none", "--workers", "1"])
            self.assertEqual(rc, 0)
            data = {s: self._load(out, s) for s in p.OUT_SPLITS}
            names = [c["name"] for c in data["train"]["categories"]]
            self.assertEqual(names, ["alpha", "beta", "gamma"])  # first appearance: floating (by id), then piles
            name_of = {c["id"]: c["name"] for c in data["train"]["categories"]}
            band = {4: "alpha", 60: "beta", 100: "gamma"}
            img_ids, ann_ids = [], []
            for s, dd in data.items():
                self.assertEqual(dd["categories"], data["train"]["categories"])  # same list in every split
                img_ids += [im["id"] for im in dd["images"]]
                ann_ids += [a["id"] for a in dd["annotations"]]
                for a in dd["annotations"]:
                    self.assertEqual(name_of[a["category_id"]], band[int(a["bbox"][0])])  # mapped by NAME
                for im in dd["images"]:
                    self.assertTrue(os.path.exists(os.path.join(out, s, im["file_name"])))
            self.assertEqual(len(img_ids), len(set(img_ids)))
            self.assertEqual(len(ann_ids), len(set(ann_ids)))
            self.assertGreaterEqual(min(img_ids + ann_ids), 1)
            # piles: 16 frames = 4 piles of 4, one pile (4 frames) to valid
            pile_valid = [im for im in data["valid"]["images"] if im["file_name"].startswith("s1_")]
            pile_train = [im for im in data["train"]["images"] if im["file_name"].startswith("s1_")]
            self.assertEqual((len(pile_valid), len(pile_train)), (4, 12))
            frames = lambda ims: {int(im["file_name"].split("_")[1]) // 4 for im in ims}  # noqa: E731
            self.assertFalse(frames(pile_valid) & frames(pile_train))
            self.assertEqual(len([im for im in data["test"]["images"]]), 3)  # floating test only

            out2 = os.path.join(tmp, "out2")
            p.main([out2, "--source", f"{piles},group=4,valid=0.25", "--source", f"{floating},weight=2",
                    "--crop-train", "random:2", "--crop-valid", "center", "--crop-test", "tiles", "--workers", "1"])
            d2 = {s: self._load(out2, s) for s in p.OUT_SPLITS}
            self.assertEqual([c["name"] for c in d2["train"]["categories"]], ["beta", "gamma", "alpha"])
            sizes = {(im["width"], im["height"]) for s in d2 for im in d2[s]["images"]}
            self.assertEqual(sizes, {(72, 72)})  # every crop square, side = image height
            ntrain = len(d2["train"]["images"])
            self.assertEqual(ntrain, 12 * 2 + 3 * 2 * 2)  # piles 12 x random:2, floating weight 2 x random:2
            self.assertEqual(len(d2["valid"]["images"]), 4 + 3)
            self.assertEqual(len(d2["test"]["images"]), 3 * 2)  # floating test, 2 tiles each
            with open(os.path.join(out2, "prepare_report.json")) as fh:
                report = json.load(fh)
            self.assertIn("train", report["splits"])
            # center crop x 28..99 of 128: alpha (x 4..23) is gone, beta (60..79) whole, gamma (100..119) gone
            for a in d2["valid"]["annotations"]:
                self.assertEqual({c["id"]: c["name"] for c in d2["valid"]["categories"]}[a["category_id"]], "beta")
                self.assertEqual(a["bbox"], [32.0, 20.0, 20.0, 20.0])
            from PIL import Image

            for im in d2["train"]["images"][:5]:
                with Image.open(os.path.join(out2, "train", im["file_name"])) as f:
                    self.assertEqual(f.size, (72, 72))
                    self.assertFalse(os.path.samefile(os.path.join(out2, "train", im["file_name"]),
                                                      os.path.join(piles, "coco", "Replicator",
                                                                   "rgb_pile.0000.png")))

    def test_size(self):
        from PIL import Image

        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            piles, floating = os.path.join(tmp, "piles"), os.path.join(tmp, "floating")
            self._write_source(piles, ["coco"], {1: "beta"}, 4, "pile")  # 128x72 -> crops of side 72
            self.W = self.H = 64  # square source, smaller than the target
            self._write_source(floating, ["train", "val", "test"], {1: "beta"}, 2, "flt")
            self.W, self.H = 128, 72
            rgb = np.random.default_rng(1).integers(0, 256, (72, 128, 3), dtype=np.uint8)  # texture: resampling shows
            Image.fromarray(rgb).save(os.path.join(piles, "coco", "Replicator", "rgb_pile.0000.png"))
            for size, smaller, side in ((72, "upscale", 72), (48, "upscale", 48), (72, "skip", 72)):
                out = os.path.join(tmp, f"out_{size}_{smaller}")
                p.main([out, "--source", piles, "--source", floating, "--crop-train", "tiles", "--size", str(size),
                        "--smaller", smaller, "--workers", "1"])
                tr = self._load(out, "train")
                self.assertEqual({(im["width"], im["height"]) for im in tr["images"]}, {(side, side)})
                n_flt = sum(im["file_name"].startswith("s1") for im in tr["images"])
                self.assertEqual(n_flt, 0 if smaller == "skip" else 2)
                first = next(im for im in tr["images"] if im["file_name"] == "s0_000000_0.png")
                with Image.open(os.path.join(out, "train", first["file_name"])) as f:
                    got = np.asarray(f.convert("RGB"))
                if size == 72:  # native: the tile's pixels unchanged
                    np.testing.assert_array_equal(got, rgb[:, :72])
                for a in tr["annotations"]:
                    m = mask_utils.decode(a["segmentation"])
                    self.assertEqual(m.shape, (side, side))
                    self.assertEqual(a["area"], float(m.sum()))
                    self.assertEqual(a["bbox"], list(map(float, mask_utils.toBbox(a["segmentation"]))))
                if size == 48:  # beta at x 60..79, y 20..39 of 128x72; tile 0 = x 0..71 -> scaled by 48/72
                    a = next(a for a in tr["annotations"] if a["image_id"] == first["id"])
                    np.testing.assert_allclose(a["bbox"], [40, 13.333, 8, 13.333], atol=1.01)


if __name__ == "__main__":
    unittest.main()
