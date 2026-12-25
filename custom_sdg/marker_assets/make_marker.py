#!/usr/bin/env python3
"""Parametric 3D models of a felt-tip marker (test object for perception, maintainer 2026-11-21).

Writes, per colour: `<colour>_capped.obj`, `<colour>_uncapped.obj`, plus one `cap.obj` (white), each with a shared
`marker.mtl` and a colour atlas `marker_atlas.png`; units are metres. Object frame: X along the marker axis from the
back end towards the tip, origin on the axis at the middle of the uncapped marker (75.5 mm from the back end), for
both marker variants; the cap alone is centred on its own length. `--drawing` also writes a side-view PNG.

All dimensions are in DIM (mm), measured by the maintainer; values marked "assumed" were not measured.
"""
import argparse
import math
import os
import struct
import zlib

import numpy as np

DIM = {
    "back_len": 8.0, "back_d": 9.5, "back_end_radius": 4.0,
    "barrel_len": 100.0, "barrel_d": 12.7,
    "taper_len": 30.0, "taper_d0": 11.0, "taper_d1": 9.0,      # step 12.7 -> 11 at the taper start (assumed)
    "neck_len": 5.0, "neck_d": 7.0,
    "tip_len": 8.0, "tip_d": 5.0,
    "capped_len": 157.0,
    "cap_len": 54.5, "cap_d": 14.0, "cap_end_radius": 6.0,     # closed end rounded with almost the full radius
    "bump_len": 13.0, "bump_d": 15.0, "bump_count": 9,          # at the cap's open end; rounded lobes
    "bump_valley_d": 13.6,                                       # diameter between the lobes (assumed)
    "bump_sharpness": 1.5,                                       # lobe shape (maintainer chose option A)
    "bump_taper": 2.0,                                           # lobes end sharp at the open end and taper
                                                                 # linearly into the cap over this length (assumed)
    "cap_wall": 0.65,                                            # inner bore = cap_d - 2*wall (assumed)
    "slot_outer_d": 10.0, "slot_inner_d": 7.0, "slot_bridge": 2.0, "slot_count": 3,  # through slots in the top
}
# Approximate sRGB of the 12 marker barrels (from the maintainer's photo).
COLOURS = {
    "yellow": (245, 205, 20), "orange": (240, 120, 20), "red": (200, 20, 30), "pink": (240, 170, 175),
    "light_blue": (150, 205, 235), "blue": (20, 50, 180), "violet": (80, 50, 160), "light_green": (90, 200, 110),
    "dark_green": (20, 140, 70), "brown": (95, 55, 35), "grey": (150, 150, 145), "black": (25, 25, 25),
}
WHITE = (240, 240, 235)
# Felt tip: the ink colour, darker but not more saturated (maintainer), so every sRGB channel is scaled alike.
TIP_DARKEN = 0.55  # assumed; adjust from a photo
TIPS = {f"{n}_tip": tuple(round(v * TIP_DARKEN) for v in rgb) for n, rgb in COLOURS.items()}
N_THETA = 180


def body_profile(d):
    """(z, r) points of the uncapped marker from the back end (z=0) to the tip, with a part name per segment."""
    segs = []
    rb, re = d["back_d"] / 2, d["back_end_radius"]
    z = 0.0
    back = [(z + re - re * math.cos(a), (rb - re) + re * math.sin(a)) for a in np.linspace(0, math.pi / 2, 10)]
    back.insert(0, (0.0, 0.0))
    back.append((d["back_len"], rb))
    segs.append(("back", back))
    z = d["back_len"]
    segs.append(("barrel", [(z, rb), (z, d["barrel_d"] / 2), (z + d["barrel_len"], d["barrel_d"] / 2)]))
    z += d["barrel_len"]
    t = np.linspace(0, 1, 16)
    r_t = d["taper_d0"] / 2 + (d["taper_d1"] - d["taper_d0"]) / 2 * (1 - np.cos(math.pi * t)) / 2
    segs.append(("taper", [(z, d["barrel_d"] / 2)] + [(z + d["taper_len"] * a, r) for a, r in zip(t, r_t)]))
    z += d["taper_len"]
    segs.append(("neck", [(z, d["taper_d1"] / 2), (z, d["neck_d"] / 2), (z + d["neck_len"], d["neck_d"] / 2)]))
    z += d["neck_len"]
    t = np.linspace(0, 1, 16)
    r_tip = d["tip_d"] / 2 * np.power(np.clip(1 - t ** 2, 0, 1), 0.5)  # continuous curve to the point
    segs.append(("tip", [(z, d["neck_d"] / 2)] + [(z + d["tip_len"] * a, r) for a, r in zip(t, r_tip)]))
    return segs


def cap_profile(d, z0):
    """Outer and inner (bore) profiles of the cap starting at z0 (open end)."""
    ro, re = d["cap_d"] / 2, d["cap_end_radius"]
    z1 = z0 + d["cap_len"]
    outer = [(z, ro) for z in np.linspace(z0, z0 + d["bump_len"], 27)] + [(z1 - re, ro)]
    outer += [(cap_top_z(d, z0, r), r) for r in cap_top_radii(d)[1:]]
    ri = ro - d["cap_wall"]
    inner = [(z0, ri), (z1 - re, ri)] + [(cap_inner_z(d, z0, r), r) for r in cap_top_radii(d) if r < ri - 1e-9]
    return outer, inner


def cap_inner_z(d, z0, r):
    """Height of the inside of the cap's top at radius r: the outer rounding offset inwards by the wall."""
    ro, re, t = d["cap_d"] / 2, d["cap_end_radius"], d["cap_wall"]
    z1, c = z0 + d["cap_len"], ro - re
    return z1 - t if r <= c else z1 - re + math.sqrt(max(0.0, (re - t) ** 2 - (r - c) ** 2))


def cap_top_radii(d):
    """Descending radii sampling the rounded top, including the slot ring's edges."""
    ro = d["cap_d"] / 2
    return sorted(set(np.round(np.r_[np.linspace(ro, 0.0, 29), d["slot_outer_d"] / 2, d["slot_inner_d"] / 2], 6)),
                  reverse=True)


def cap_top_z(d, z0, r):
    """Height of the cap's rounded top at radius r (fillet of cap_end_radius, flat in the middle)."""
    ro, re = d["cap_d"] / 2, d["cap_end_radius"]
    z1, c = z0 + d["cap_len"], ro - re
    return z1 if r <= c else z1 - re + math.sqrt(max(0.0, re * re - (r - c) ** 2))


def in_slot(d, k):
    """True if angular segment k lies in a slot (bridges centred at 0, 120, 240 degrees)."""
    step = 360.0 / N_THETA
    sector = 360.0 / d["slot_count"]
    centre = ((k + 0.5) * step) % sector
    r_mean = (d["slot_outer_d"] + d["slot_inner_d"]) / 4
    half_bridge = math.degrees(d["slot_bridge"] / 2 / r_mean)
    return min(centre, sector - centre) > half_bridge


def in_slot_band(d, ra, rb):
    lo, hi = d["slot_inner_d"] / 2 - 1e-6, d["slot_outer_d"] / 2 + 1e-6
    return lo <= min(ra, rb) and max(ra, rb) <= hi


def bump_radius(z, theta, r, d, z0):
    """Outer radius of the cap at (z, theta) for profile radius r: rounded lobes over the first bump_len mm."""
    ro, rb, rv = d["cap_d"] / 2, d["bump_d"] / 2, d["bump_valley_d"] / 2
    s = (z - z0) / d["bump_len"]
    if s < 0 or s > 1 or r < ro - 1e-9:
        return r
    along = min(1.0, (1 - s) * d["bump_len"] / d["bump_taper"])  # full height from the open end, linear taper
    k = d["bump_sharpness"]  # rounded lobes, flatter tops and steeper sides as k grows
    around = 0.5 + 0.5 * math.tanh(k * math.cos(d["bump_count"] * theta)) / math.tanh(k)
    return ro + ((rv + (rb - rv) * around) - ro) * along


class Mesh:
    def __init__(self):
        self.v, self.vt, self.f = [], [], []

    def revolve(self, pts, uv, radius_fn=None, flip=False, skip=None):
        """Surface of revolution about X of the (z, r) polyline; uv = atlas texel centre for this part."""
        self.vt.append(uv)
        ti = len(self.vt)
        rings = []
        for z, r in pts:
            ring = []
            for k in range(N_THETA):
                th = 2 * math.pi * k / N_THETA
                rr = radius_fn(z, th, r) if (radius_fn and r > 0) else r
                self.v.append((z, rr * math.cos(th), rr * math.sin(th)))
                ring.append(len(self.v))
            rings.append(ring)
        for a, b in zip(rings, rings[1:]):
            for k in range(N_THETA):
                if skip and skip(a, b, k):
                    continue
                k2 = (k + 1) % N_THETA
                tri = [(a[k], b[k2], b[k]), (a[k], a[k2], b[k2])]  # outward normals for a profile in +z
                for t in tri:
                    p = [self.v[i - 1] for i in t]
                    if p[0] == p[1] or p[1] == p[2] or p[0] == p[2]:
                        continue  # zero-area triangle at the axis
                    self.f.append((t[::-1] if flip else t, ti))

    def quad(self, p, uv, want):
        """Two triangles over 4 points (in order), oriented so the normal points along `want`."""
        self.vt.append(uv)
        ti = len(self.vt)
        base = len(self.v)
        self.v.extend(p)
        for t in ((0, 1, 2), (0, 2, 3)):
            a, b, c = (np.array(p[i]) for i in t)
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-12:
                continue
            idx = tuple(base + 1 + i for i in t)
            self.f.append((idx if n @ want > 0 else idx[::-1], ti))

    def write_obj(self, path, offset_mm):
        with open(path, "w") as o:
            o.write("mtllib marker.mtl\nusemtl atlas\n")
            for x, y, z in self.v:
                o.write(f"v {(x - offset_mm) / 1000:.6f} {y / 1000:.6f} {z / 1000:.6f}\n")
            for u, w in self.vt:
                o.write(f"vt {u:.4f} {w:.4f}\n")
            for (a, b, c), t in self.f:
                o.write(f"f {a}/{t} {b}/{t} {c}/{t}\n")


def write_atlas(path, colours):
    """One texel column per colour; returns {name: (u, v)} texel centres."""
    names = list(colours)
    w = len(names)
    raw = b"".join(b"\x00" + b"".join(bytes(colours[n]) for n in names) for _ in range(1))
    chunk = lambda t, data: struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, 1, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return {n: ((i + 0.5) / w, 0.5) for i, n in enumerate(names)}


class RingRadius:
    """Radius of the ring that starts at a given 1-based vertex index (rings start at theta = 0, on +y)."""
    def __init__(self, mesh):
        self.m = mesh

    def __getitem__(self, idx):
        x, y, z = self.m.v[idx - 1]
        return math.hypot(y, z)


def slot_walls(m, d, z0, uv):
    """Side walls of the through slots, between the rounded top and the inner end wall."""
    r_in, r_out = d["slot_inner_d"] / 2, d["slot_outer_d"] / 2
    band = [r for r in cap_top_radii(d) if r_in - 1e-6 <= r <= r_out + 1e-6][::-1]  # ascending
    step = 2 * math.pi / N_THETA
    pt = lambda z, r, th: (z, r * math.cos(th), r * math.sin(th))
    for k in range(N_THETA):
        if not in_slot(d, k):
            continue
        ta, tb = k * step, (k + 1) * step
        for r, sign in ((r_in, 1.0), (r_out, -1.0)):  # inner wall faces outwards into the slot, outer faces inwards
            zt = cap_top_z(d, z0, r)
            tm = (ta + tb) / 2
            zi = cap_inner_z(d, z0, r)
            m.quad([pt(zt, r, ta), pt(zt, r, tb), pt(zi, r, tb), pt(zi, r, ta)], uv,
                   np.array([0.0, sign * math.cos(tm), sign * math.sin(tm)]))
        for th, nb, sign in ((ta, k - 1, 1.0), (tb, k + 1, -1.0)):  # end walls next to a bridge face into the slot
            if in_slot(d, nb % N_THETA):
                continue
            tang = np.array([0.0, -math.sin(th), math.cos(th)]) * sign
            for r1, r2 in zip(band, band[1:]):
                m.quad([pt(cap_top_z(d, z0, r1), r1, th), pt(cap_top_z(d, z0, r2), r2, th),
                        pt(cap_inner_z(d, z0, r2), r2, th), pt(cap_inner_z(d, z0, r1), r1, th)], uv, tang)


def build(d, uv, ink, with_body=True, with_cap=True):
    m = Mesh()
    segs = body_profile(d)
    uncapped_len = segs[-1][1][-1][0]
    cap_z0 = d["capped_len"] - d["cap_len"]
    if with_body:
        for part, pts in segs:
            m.revolve(pts, uv["white"] if part == "back" else uv[f"{ink}_tip"] if part == "tip" else uv[ink])
    if with_cap:
        outer, inner = cap_profile(d, cap_z0)
        skip = lambda a, b, k: in_slot(d, k) and in_slot_band(d, ring_r[a[0]], ring_r[b[0]])
        ring_r = RingRadius(m)
        m.revolve(outer, uv["white"], radius_fn=lambda z, th, r: bump_radius(z, th, r, d, cap_z0), skip=skip)
        m.revolve([(cap_z0, outer[0][1]), (cap_z0, inner[0][1])], uv["white"], flip=True,  # open-end face, faces -X
                  radius_fn=lambda z, th, r: bump_radius(z, th, r, d, cap_z0))
        m.revolve(inner, uv["white"], flip=True, skip=skip)
        slot_walls(m, d, cap_z0, uv["white"])
    return m, uncapped_len, cap_z0


def drawing(d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 3.6))
    for part, pts in body_profile(d):
        z, r = np.array(pts).T
        c = "0.6" if part == "back" else "tab:green"
        ax.plot(z, r, c, lw=1.5); ax.plot(z, -r, c, lw=1.5)
    z0 = d["capped_len"] - d["cap_len"]
    outer, inner = cap_profile(d, z0)
    zo, ro = np.array(outer).T
    rb = np.array([max(bump_radius(z, th, d["cap_d"] / 2, d, z0) for th in np.linspace(0, 2 * math.pi, 90)) for z in zo])
    zz = np.linspace(z0, z0 + d["bump_len"], 30)
    rbump = [max(bump_radius(z, th, d["cap_d"] / 2, d, z0) for th in np.linspace(0, 2 * math.pi, 90)) for z in zz]
    for s in (1, -1):
        ax.plot(zo, s * ro, "k--", lw=1); ax.plot(zz, s * np.array(rbump), "k:", lw=1)
        zi, ri = np.array(inner).T; ax.plot(zi, s * ri, color="0.75", lw=0.8)
    marks = np.cumsum([0, d["back_len"], d["barrel_len"], d["taper_len"], d["neck_len"], d["tip_len"]])
    for zm in marks:
        ax.axvline(zm, color="0.85", lw=0.6)
    labels = ["back 8", "barrel 100 x 12.7", "taper 30: 11->9", "neck 5 x 7", "tip 8: 5->0"]
    for a, b, t in zip(marks, marks[1:], labels):
        ax.text((a + b) / 2, -11.5, t, ha="center", fontsize=8)
    ax.text(z0 + d["cap_len"] / 2, 11.2, f"cap {d['cap_len']} x {d['cap_d']} (bumps {d['bump_len']} long, "
            f"{d['bump_count']} x d{d['bump_d']} at open end), capped length {d['capped_len']}", ha="center", fontsize=8)
    ax.set_aspect("equal"); ax.set_xlim(-3, 160); ax.set_ylim(-13.5, 13.5)
    ax.set_xlabel("mm from the back end (green: marker body, grey: back end, dashed: cap)")
    fig.tight_layout(); fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--colours", nargs="*", default=list(COLOURS))
    ap.add_argument("--drawing", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    uv = write_atlas(os.path.join(a.out_dir, "marker_atlas.png"), {**COLOURS, **TIPS, "white": WHITE})
    with open(os.path.join(a.out_dir, "marker.mtl"), "w") as f:
        f.write("newmtl atlas\nKd 1 1 1\nmap_Kd marker_atlas.png\n")
    for c in a.colours:
        m, length, _ = build(DIM, uv, c); m.write_obj(os.path.join(a.out_dir, f"{c}_capped.obj"), length / 2)
        m, length, _ = build(DIM, uv, c, with_cap=False); m.write_obj(os.path.join(a.out_dir, f"{c}_uncapped.obj"), length / 2)
    m, _, z0 = build(DIM, uv, "white", with_body=False)
    m.write_obj(os.path.join(a.out_dir, "cap.obj"), z0 + DIM["cap_len"] / 2)
    if a.drawing:
        drawing(DIM, os.path.join(a.out_dir, "marker_side_view.png"))
    print("wrote", len(a.colours), "colours x 2 variants + cap to", a.out_dir)


if __name__ == "__main__":
    main()
