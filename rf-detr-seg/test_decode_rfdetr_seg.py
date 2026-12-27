#!/usr/bin/env python3
"""Pure-NumPy tests for the stretch / Isaac ROS letterbox geometry of decode_rfdetr_seg.py.

  python3 -m unittest test_decode_rfdetr_seg.py      (or: python3 -m pytest test_decode_rfdetr_seg.py)
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_rfdetr_seg import (IMAGENET_MEAN, IMAGENET_STD, Placement, decode,  # noqa: E402
                               isaac_letterbox_rect, masks_to_source, preprocess)

SRC_W, SRC_H = 1280, 720


def _one_detection(box_net_cxcywh, mask_logits, num_classes=3, cls=1):
    """Raw outputs with a single confident query (class cls) and one low-score filler query."""
    dets = np.array([box_net_cxcywh, [0.5, 0.5, 0.1, 0.1]], np.float32)
    labels = np.full((2, num_classes + 1), -10.0, np.float32)
    labels[0, cls] = 10.0
    masks = np.stack([mask_logits, np.full_like(mask_logits, -10.0)]).astype(np.float32)
    return dets, labels, masks


def _box_to_net(box_xyxy, place: Placement, img_w=SRC_W, img_h=SRC_H):
    """Source-pixel xyxy -> network-normalised cxcywh (the forward of decode()'s box mapping)."""
    x1, y1, x2, y2 = box_xyxy
    nx1, nx2 = place.x0 + x1 / img_w * place.w, place.x0 + x2 / img_w * place.w
    ny1, ny2 = place.y0 + y1 / img_h * place.h, place.y0 + y2 / img_h * place.h
    return [(nx1 + nx2) / 2, (ny1 + ny2) / 2, nx2 - nx1, ny2 - ny1]


class LetterboxGeometry(unittest.TestCase):
    def test_isaac_rect_values(self):
        # GXF GetScaledROI: int(src_h / src_w * net_w), centred with integer division.
        self.assertEqual(isaac_letterbox_rect(1280, 720, 640, 640), (0, 140, 640, 360))  # the YOLOv8 pipeline
        self.assertEqual(isaac_letterbox_rect(1280, 720, 432, 432), (0, 94, 432, 243))  # RF-DETR-Seg Medium
        self.assertEqual(isaac_letterbox_rect(1280, 720, 384, 384), (0, 84, 384, 216))  # RF-DETR-Seg Small
        self.assertEqual(isaac_letterbox_rect(720, 1280, 640, 640), (140, 0, 360, 640))  # portrait: side bands
        self.assertEqual(isaac_letterbox_rect(640, 640, 432, 432), (0, 0, 432, 432))  # square: no bands

    def test_preprocess_bands_black_and_content(self):
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 256, (SRC_H, SRC_W, 3), dtype=np.uint8)
        nchw, place = preprocess(rgb, 432, 432, letterbox=True)
        self.assertEqual(nchw.shape, (1, 3, 432, 432))
        self.assertEqual(place.pixel_rect(432, 432), (0, 94, 432, 243))
        black = (0.0 - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
        for c in range(3):  # bands = black pixels after normalisation: rows 0..93 and 337..431
            self.assertTrue(np.all(nchw[0, c, :94] == np.float32(black[c])))
            self.assertTrue(np.all(nchw[0, c, 337:] == np.float32(black[c])))
        # content = the stretch preprocessing of the image at the content size (243x432)
        content, _ = preprocess(rgb, 243, 432)
        np.testing.assert_array_equal(nchw[0, :, 94:337], content[0])

    def test_stretch_default_placement(self):
        rgb = np.zeros((SRC_H, SRC_W, 3), np.uint8)
        nchw, place = preprocess(rgb, 432, 432)
        self.assertEqual(place, Placement())
        self.assertEqual(nchw.shape, (1, 3, 432, 432))


class BoxRoundTrip(unittest.TestCase):
    def test_known_box_round_trips(self):
        box = (213.4, 101.7, 777.9, 655.2)
        for letterbox in (False, True):
            for net in (384, 432, 640):
                place = Placement.letterbox(SRC_W, SRC_H, net, net) if letterbox else Placement()
                dets, labels, masks = _one_detection(_box_to_net(box, place), np.zeros((net // 4, net // 4)))
                inst = decode(dets, labels, masks, (SRC_H, SRC_W), placement=place)
                self.assertEqual(len(inst.scores), 1)
                self.assertEqual(int(inst.class_ids[0]), 1)
                np.testing.assert_allclose(inst.boxes_xyxy[0], box, atol=2e-3, err_msg=f"lb={letterbox} net={net}")

    def test_yolo_overlay_formula(self):
        # isaac_ros_5/validation/overlay.py:25: full-image x = 2 * x_net, y = 2 * (y_net - 140) for 1280x720 @ 640.
        place = Placement.letterbox(SRC_W, SRC_H, 640, 640)
        x1, y1, x2, y2 = 100.0, 200.0, 300.0, 260.0  # network pixels
        dets, labels, masks = _one_detection([(x1 + x2) / 1280, (y1 + y2) / 1280, (x2 - x1) / 640, (y2 - y1) / 640],
                                             np.zeros((160, 160)))
        inst = decode(dets, labels, masks, (SRC_H, SRC_W), placement=place)
        np.testing.assert_allclose(inst.boxes_xyxy[0], [2 * x1, 2 * (y1 - 140), 2 * x2, 2 * (y2 - 140)], atol=1e-3)


class MaskRoundTrip(unittest.TestCase):
    def _ramp(self, net, place, axis, edge_src):
        """Mask logits (net/4 grid) that are linear along `axis` and cross zero at source coordinate edge_src.

        Bilinear interpolation reproduces a linear function exactly, so after decoding the foreground must start at
        exactly the first source pixel whose centre lies past edge_src."""
        g = net // 4
        coords = np.arange(g, dtype=np.float64) + 0.5  # cell centres in grid units
        if axis == 0:
            edge_grid = (place.y0 + edge_src / SRC_H * place.h) * g
            return np.repeat((coords - edge_grid)[:, None], g, 1)
        edge_grid = (place.x0 + edge_src / SRC_W * place.w) * g
        return np.repeat((coords - edge_grid)[None, :], g, 0)

    def test_edges_exact_direct(self):
        for letterbox in (False, True):
            for net in (384, 432):
                place = Placement.letterbox(SRC_W, SRC_H, net, net) if letterbox else Placement()
                for axis, edge, first in ((0, 300.3, 300), (0, 450.9, 451), (1, 611.2, 611), (1, 900.7, 901)):
                    fg = masks_to_source(self._ramp(net, place, axis, edge)[None], (SRC_H, SRC_W), place)[0]
                    line = fg[:, 640] if axis == 0 else fg[360, :]
                    self.assertEqual(int(np.argmax(line)), first, f"lb={letterbox} net={net} axis={axis}")
                    self.assertTrue(line[first:].all() and not line[:first].any())

    def test_rectangle_round_trips(self):
        # Source rectangle rows 250..469, cols 333..790 -> logits on the grid -> decode: same rectangle.
        r0, r1, c0, c1 = 250, 470, 333, 791
        for letterbox in (False, True):
            net = 432
            place = Placement.letterbox(SRC_W, SRC_H, net, net) if letterbox else Placement()
            g = net // 4
            gc = np.arange(g) + 0.5
            gy = lambda v: (place.y0 + v / SRC_H * place.h) * g  # noqa: E731  source -> grid coordinate
            gx = lambda v: (place.x0 + v / SRC_W * place.w) * g  # noqa: E731
            ly = np.minimum(gc - gy(r0), gy(r1) - gc)[:, None]
            lx = np.minimum(gc - gx(c0), gx(c1) - gc)[None, :]
            fg = masks_to_source(np.minimum(ly, lx)[None], (SRC_H, SRC_W), place)[0]
            rows, cols = np.flatnonzero(fg.any(1)), np.flatnonzero(fg.any(0))
            self.assertEqual((rows[0], rows[-1] + 1, cols[0], cols[-1] + 1), (r0, r1, c0, c1), f"lb={letterbox}")
            ref = np.zeros_like(fg)
            ref[r0:r1, c0:c1] = True
            self.assertGreater((fg & ref).sum() / (fg | ref).sum(), 0.995)

    def test_isaac_chain_yolo_example(self):
        # Binary mask at network resolution (640x640) rows 200..299, cols 100..199 -> CropNode y=140 (360 rows) ->
        # ResizeNode x2 to 1280x720 -> FoundationPose "> 0": rows 120..319 and cols 200..399, dilated by one pixel.
        net_mask = np.full((640, 640), -1.0, np.float32)
        net_mask[200:300, 100:200] = 1.0
        place = Placement.letterbox(SRC_W, SRC_H, 640, 640)
        fg = masks_to_source(net_mask[None], (SRC_H, SRC_W), place, "isaac", (640, 640))[0]
        rows, cols = np.flatnonzero(fg.any(1)), np.flatnonzero(fg.any(0))
        self.assertEqual((rows[0], rows[-1], cols[0], cols[-1]), (119, 320, 199, 400))
        self.assertEqual(int(fg.sum()), (320 - 119 + 1) * (400 - 199 + 1))

    def test_isaac_chain_from_low_res_logits(self):
        # RF-DETR logits are at net/4; the isaac chain upsamples them to the network input first. A rectangle that
        # comes back as the "direct" mask grown by at most 2 source pixels per side (the linear-resize dilation).
        net, g = 432, 108
        place = Placement.letterbox(SRC_W, SRC_H, net, net)
        logits = np.full((g, g), -5.0, np.float32)
        logits[40:60, 30:70] = 5.0
        direct = masks_to_source(logits[None], (SRC_H, SRC_W), place)[0]
        isaac = masks_to_source(logits[None], (SRC_H, SRC_W), place, "isaac", (net, net))[0]
        self.assertFalse((direct & ~isaac).any())  # isaac contains direct
        ext = lambda m: (np.flatnonzero(m.any(1))[[0, -1]], np.flatnonzero(m.any(0))[[0, -1]])  # noqa: E731
        (dr, dc), (ir, ic) = ext(direct), ext(isaac)
        for dv, iv in ((dr, ir), (dc, ic)):
            self.assertTrue(0 <= dv[0] - iv[0] <= 2 and 0 <= iv[1] - dv[1] <= 2, (dv, iv))


import decode_rfdetr_seg as d  # noqa: E402


class TestCenterCrop(unittest.TestCase):
    """Central-square crop (maintainer's suggestion, 2026-11-21): proportions kept, outer columns dropped."""

    def test_rect_and_preprocess(self):
        p = d.Placement.center_crop(1280, 720)
        self.assertEqual(p.crop, (280, 0, 720, 720))
        rgb = np.zeros((720, 1280, 3), np.uint8)
        rgb[:, 280:1000] = 200  # inside the crop
        nchw, place = d.preprocess(rgb, 432, 432, center_crop=True, mean=(0, 0, 0), std=(1, 1, 1))
        self.assertEqual(place.crop, (280, 0, 720, 720))
        self.assertTrue(np.allclose(nchw, 200 / 255.0, atol=1e-5))  # nothing from outside the crop leaks in
        with self.assertRaises(ValueError):
            d.preprocess(rgb, 432, 432, center_crop=True, letterbox=True)

    def test_box_and_mask_round_trip(self):
        # Object occupying source x 400..520, y 300..420 -> crop coords x 120..240 -> network-normalised.
        place = d.Placement.center_crop(1280, 720)
        x1, y1, x2, y2 = 400, 300, 520, 420
        cx, cy = ((x1 + x2) / 2 - 280) / 720, ((y1 + y2) / 2) / 720
        bw, bh = (x2 - x1) / 720, (y2 - y1) / 720
        q, c, m = 3, 4, 96
        dets = np.zeros((q, 4), np.float32)
        dets[0] = [cx, cy, bw, bh]
        labels = np.full((q, c), -20.0, np.float32)
        labels[0, 2] = 5.0
        masks = np.full((q, m, m), -5.0, np.float32)
        # mask logit positive over the object's footprint in the mask grid (crop scale 720 -> 96)
        s = m / 720
        masks[0, int(y1 * s):int(np.ceil(y2 * s)), int((x1 - 280) * s):int(np.ceil((x2 - 280) * s))] = 5.0
        inst = d.decode(dets, labels, masks, (720, 1280), threshold=0.5, placement=place)
        self.assertEqual(len(inst.scores), 1)
        self.assertEqual(int(inst.class_ids[0]), 2)
        np.testing.assert_allclose(inst.boxes_xyxy[0], [x1, y1, x2, y2], atol=1e-3)
        mk = inst.masks[0] > 0
        self.assertFalse(mk[:, :280].any() or mk[:, 1000:].any())  # nothing outside the crop
        ys, xs = np.nonzero(mk)
        self.assertLessEqual(abs(xs.min() - x1), 8)
        self.assertLessEqual(abs(xs.max() - (x2 - 1)), 8)
        self.assertLessEqual(abs(ys.min() - y1), 8)
        self.assertLessEqual(abs(ys.max() - (y2 - 1)), 8)


class TestTiles(unittest.TestCase):
    """Overlapping square tiles (side = image height), decoded into the full frame and merged."""

    def test_geometry(self):
        self.assertEqual(d.tile_rects(1280, 720), [(0, 0, 720, 720), (560, 0, 720, 720)])
        self.assertEqual(d.tile_rects(1920, 1080), [(0, 0, 1080, 1080), (840, 0, 1080, 1080)])
        self.assertEqual(d.tile_rects(640, 640), [(0, 0, 640, 640)])
        self.assertEqual(d.tile_rects(720, 1280), [(0, 0, 720, 720), (0, 560, 720, 720)])  # portrait: along y
        self.assertEqual(len(d.tile_rects(2560, 720)), 4)  # 3.6 sides wide: 4 tiles, all overlapping
        for w, h in ((1280, 720), (1920, 1080), (2560, 720), (1440, 720)):
            r = d.tile_rects(w, h)
            self.assertEqual((r[0][0], r[-1][0] + r[-1][2]), (0, w))  # covers the full width
            for a, b in zip(r, r[1:]):
                self.assertGreaterEqual(a[0] + a[2] - b[0], 0.1 * h)  # neighbours overlap
        self.assertEqual([p.crop for p in d.Placement.tiles(1280, 720)], d.tile_rects(1280, 720))
        self.assertEqual(d.inner_edges((0, 0, 720, 720), 1280, 720), (False, False, True, False))
        self.assertEqual(d.inner_edges((560, 0, 720, 720), 1280, 720), (True, False, False, False))

    def test_preprocess_tiles(self):
        rgb = np.zeros((720, 1280, 3), np.uint8)
        rgb[:, :560] = 50  # only in tile 0
        rgb[:, 560:720] = 120  # overlap
        rgb[:, 720:] = 200  # only in tile 1
        nchw, places = d.preprocess_tiles(rgb, 432, 432, mean=(0, 0, 0), std=(1, 1, 1))
        self.assertEqual(nchw.shape, (2, 3, 432, 432))
        self.assertEqual([p.crop for p in places], [(0, 0, 720, 720), (560, 0, 720, 720)])
        for t, (x0, *_r) in enumerate(p.crop for p in places):
            ref = d.preprocess_crop(rgb, places[t].crop, 432, 432, (0, 0, 0), (1, 1, 1))
            np.testing.assert_array_equal(nchw[t], ref[0])
        self.assertAlmostEqual(float(nchw[0, 0, 200, 10]), 50 / 255, places=5)
        self.assertAlmostEqual(float(nchw[0, 0, 200, 425]), 120 / 255, places=5)  # tile 0, right end = overlap
        self.assertAlmostEqual(float(nchw[1, 0, 200, 10]), 120 / 255, places=5)  # tile 1, left end = overlap
        self.assertAlmostEqual(float(nchw[1, 0, 200, 425]), 200 / 255, places=5)

    def test_native_tiles_no_resize(self):
        # network input 720 = tile side: the tile pixels go in unresampled (only /255 and mean/std)
        rgb = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        nchw, places = d.preprocess_tiles(rgb, 720, 720, mean=(0, 0, 0), std=(1, 1, 1))
        self.assertEqual(nchw.shape, (2, 3, 720, 720))
        np.testing.assert_allclose(nchw[1], rgb[:, 560:].transpose(2, 0, 1) / 255.0, atol=1e-7)
        nchw_pil, _ = d.preprocess_tiles(rgb, 720, 720, mean=(0, 0, 0), std=(1, 1, 1), pil_resize=True)
        np.testing.assert_array_equal(nchw_pil, nchw)

    @staticmethod
    def _inst(rects, classes, scores, hw=(720, 1280)):
        """Instances with rectangular full-frame masks; rects (x1, y1, x2, y2) are also the boxes."""
        masks = np.zeros((len(rects), *hw), np.uint8)
        for i, (x1, y1, x2, y2) in enumerate(rects):
            masks[i, y1:y2, x1:x2] = 255
        return d.Instances(np.asarray(rects, np.float32).reshape(-1, 4), np.asarray(classes, np.int64),
                           np.asarray(scores, np.float32), np.arange(len(rects), dtype=np.int64), masks)

    def test_merge_part_in_overlap_seen_by_both(self):
        crops = d.tile_rects(1280, 720)
        a = self._inst([(600, 300, 700, 400)], [3], [0.80])
        b = self._inst([(601, 300, 700, 401)], [3], [0.90])
        m = d.merge_tiles([a, b], crops, (720, 1280))
        self.assertEqual(len(m.scores), 1)
        self.assertEqual(int(m.extra["tile"][0]), 1)  # neither touches an inner edge: higher score wins
        self.assertAlmostEqual(float(m.scores[0]), 0.90, places=6)

    def test_merge_cut_part_yields_to_whole_view(self):
        # Part x 650..800: tile A (0..720) sees x 650..720, cut by its inner edge at 720; tile B (560..1280) sees all.
        # A scores higher. Full-frame mask IoU is 70/150 < 0.5, but inside the shared region the masks agree.
        crops = d.tile_rects(1280, 720)
        a = self._inst([(650, 300, 720, 400)], [3], [0.95])
        b = self._inst([(650, 300, 800, 400)], [3], [0.70])
        m = d.merge_tiles([a, b], crops, (720, 1280))
        self.assertEqual(len(m.scores), 1)
        self.assertEqual(int(m.extra["tile"][0]), 1)
        np.testing.assert_array_equal(m.boxes_xyxy[0], [650, 300, 800, 400])
        self.assertFalse(bool(m.extra["touches_edge"][0]))
        # mirror case: part cut by B's inner (left) edge at 560, whole in A
        a = self._inst([(480, 100, 600, 200)], [1], [0.60])
        b = self._inst([(560, 100, 600, 200)], [1], [0.99])
        m = d.merge_tiles([a, b], crops, (720, 1280))
        self.assertEqual((len(m.scores), int(m.extra["tile"][0])), (1, 0))

    def test_merge_keeps_distinct(self):
        crops = d.tile_rects(1280, 720)
        a = self._inst([(600, 300, 700, 400), (100, 100, 200, 200), (600, 500, 650, 550)], [3, 3, 2], [0.9, 0.9, 0.9])
        b = self._inst([(600, 300, 700, 400), (900, 100, 1000, 200), (600, 500, 650, 550), (600, 300, 700, 400)],
                       [4, 3, 2, 3], [0.8, 0.8, 0.8, 0.5])
        # a0/b0/b3 same mask, whatever the class: one; a1/b1 disjoint: both kept; a2/b2 same mask: one.
        m = d.merge_tiles([a, b], crops, (720, 1280))
        self.assertEqual(len(m.scores), 4)
        self.assertTrue(np.all(np.diff(m.scores) <= 0))  # sorted by score
        self.assertEqual(sorted(zip(m.extra["tile"].tolist(), m.class_ids.tolist())),
                         [(0, 2), (0, 3), (0, 3), (1, 3)])
        # the same mask twice in one tile: one; two crossing parts: both kept
        same_tile = self._inst([(100, 300, 300, 330), (100, 300, 300, 330), (185, 215, 215, 415)], [3, 4, 3],
                               [0.9, 0.8, 0.7])
        m = d.merge_tiles([same_tile, self._inst([], [], [])], crops, (720, 1280))
        self.assertEqual(m.query_index.tolist(), [0, 2])
        self.assertEqual(len(d.merge_tiles([self._inst([], [], []), self._inst([], [], [])], crops,
                                           (720, 1280)).scores), 0)

    def test_merge_join_cut_opt_in(self):
        # Part x 400..900 is longer than the overlap (560..720): A sees 400..720, B sees 560..900, both cut.
        crops = d.tile_rects(1280, 720)
        a = self._inst([(400, 300, 720, 340)], [3], [0.9])
        b = self._inst([(560, 300, 900, 340)], [3], [0.8])
        m = d.merge_tiles([a, b], crops, (720, 1280))  # default: one piece (A's, higher score)
        self.assertEqual(len(m.scores), 1)
        np.testing.assert_array_equal(m.boxes_xyxy[0], [400, 300, 720, 340])
        m = d.merge_tiles([a, b], crops, (720, 1280), join_cut=True)
        self.assertEqual(len(m.scores), 1)
        np.testing.assert_array_equal(m.boxes_xyxy[0], [400, 300, 900, 340])
        self.assertEqual(int((m.masks[0] > 0).sum()), 500 * 40)
        self.assertAlmostEqual(float(m.scores[0]), 0.9, places=6)
        # a cut piece next to a WHOLE view is not joined, the whole view wins as before
        a = self._inst([(650, 300, 720, 400)], [3], [0.95])
        b = self._inst([(650, 300, 800, 400)], [3], [0.70])
        m = d.merge_tiles([a, b], crops, (720, 1280), join_cut=True)
        np.testing.assert_array_equal(m.boxes_xyxy[0], [650, 300, 800, 400])

    def test_merge_threshold_configurable(self):
        crops = d.tile_rects(1280, 720)
        a = self._inst([(600, 300, 700, 400)], [3], [0.9])
        b = self._inst([(600, 300, 700, 340)], [3], [0.8])  # IoU 0.4
        self.assertEqual(len(d.merge_tiles([a, b], crops, (720, 1280), iou_threshold=0.5).scores), 2)
        self.assertEqual(len(d.merge_tiles([a, b], crops, (720, 1280), iou_threshold=0.3).scores), 1)

    @staticmethod
    def _tile_outputs(parts, crop, q=6, c=4, g=108):
        """Raw outputs of one tile for source-pixel parts [(x1, y1, x2, y2, cls, score_logit)] (clipped to the tile;
        parts outside it get no confident query)."""
        x0, y0, side, _ = crop
        dets = np.tile(np.float32([0.5, 0.5, 0.01, 0.01]), (q, 1))
        labels = np.full((q, c), -20.0, np.float32)
        masks = np.full((q, g, g), -5.0, np.float32)
        for i, (x1, y1, x2, y2, cls, logit) in enumerate(parts):
            u1, u2 = max(x1, x0), min(x2, x0 + side)
            if u2 <= u1:
                continue
            nx1, nx2, ny1, ny2 = (u1 - x0) / side, (u2 - x0) / side, (y1 - y0) / side, (y2 - y0) / side
            dets[i] = [(nx1 + nx2) / 2, (ny1 + ny2) / 2, nx2 - nx1, ny2 - ny1]
            labels[i, cls] = logit
            masks[i, int(round(ny1 * g)):int(round(ny2 * g)), int(round(nx1 * g)):int(round(nx2 * g))] = 5.0
        return dets, labels, masks

    def test_decode_tiles_end_to_end(self):
        places = d.Placement.tiles(1280, 720)
        parts = [(90, 180, 270, 360, 0, 3.0),  # only in tile A
                 (585, 270, 675, 450, 1, 2.0),  # fully in the overlap: both tiles
                 (675, 450, 855, 630, 2, 4.0),  # cut by A's inner edge (720), whole in B
                 (1035, 90, 1215, 180, 0, 1.0)]  # only in tile B
        outs = [self._tile_outputs(parts, p.crop) for p in places]
        dets, labels, masks = (np.stack([o[k] for o in outs]) for k in range(3))
        inst = d.decode_tiles(dets, labels, masks, (720, 1280), places, threshold=0.5, exclude_class_ids=(3,))
        self.assertEqual(len(inst.scores), 4)
        by_cls = {}
        for i in range(4):
            by_cls.setdefault(int(inst.class_ids[i]), []).append(i)
        self.assertEqual(sorted(len(v) for v in by_cls.values()), [1, 1, 2])
        cut = by_cls[2][0]
        self.assertEqual(int(inst.extra["tile"][cut]), 1)  # the whole view from B, not A's cut piece
        np.testing.assert_allclose(inst.boxes_xyxy[cut], [675, 450, 855, 630], atol=1e-3)
        for i in by_cls[0]:
            exp = [90, 180, 270, 360] if inst.boxes_xyxy[i][0] < 640 else [1035, 90, 1215, 180]
            np.testing.assert_allclose(inst.boxes_xyxy[i], exp, atol=1e-3)
        mk = inst.masks[cut] > 0
        ys, xs = np.nonzero(mk)
        self.assertTrue(abs(xs.min() - 675) <= 8 and abs(xs.max() - 854) <= 8 and abs(ys.min() - 450) <= 8)
        self.assertEqual(inst.masks.shape, (4, 720, 1280))

    def test_run_image_tiles_batched_and_looped(self):
        places = d.Placement.tiles(1280, 720)
        parts = [(585, 270, 675, 450, 1, 2.0), (1035, 90, 1215, 180, 0, 1.0)]
        outs = [self._tile_outputs(parts, p.crop) for p in places]

        class FakeRunner:
            net_h = net_w = 432
            meta = {"class_id_to_name": {"0": "a", "1": "b", "2": "c"}}
            calls = []

            def __call__(self, nchw):
                self.calls.append(nchw.shape)
                return {"dets": np.stack([o[0] for o in outs]), "labels": np.stack([o[1] for o in outs]),
                        "masks": np.stack([o[2] for o in outs])}

        r = FakeRunner()
        inst = d.run_image(r, np.zeros((720, 1280, 3), np.uint8), 0.5, fit="tiles")
        self.assertEqual(r.calls, [(2, 3, 432, 432)])  # both tiles in one batch
        self.assertEqual(len(inst.scores), 2)
        with self.assertRaises(ValueError):
            d.run_image(r, np.zeros((720, 1280, 3), np.uint8), 0.5, fit="squash")

    def test_onnx_runner_loops_static_batch_1(self):
        class Sess:
            def run(self, _, feed):
                x = feed["input"]
                assert len(x) == 1
                return [x[:, :1, 0, :4] * 0 + x[0, 0, 0, 0], x[:, :1, 0, :2]]

        r = d.OnnxRunner.__new__(d.OnnxRunner)
        r.session, r.input_name, r.static_batch, r.output_names = Sess(), "input", 1, ["dets", "labels"]
        x = np.stack([np.full((3, 8, 8), v, np.float32) for v in (1.0, 2.0)])
        out = r(x)
        self.assertEqual(out["dets"].shape, (2, 1, 4))
        self.assertEqual(out["dets"][:, 0, 0].tolist(), [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
