"""
A larger cave for the Godot simulator: two levels, a loop of interconnected passages, an inclined
passage and a vertical shaft between the levels (6 m height difference). Same building blocks as
cave_geometry.py (implicit surface, marching cubes, objects), so the Cave Tunnel scene is unchanged.

Top view (world: x east, y north, z down), level 1 at 8 m, level 2 at 14 m:

        chamber C ==== corridor (rock, bends) ==== chamber D
            |                                          \\
            |  side branch                              \\  inclined passage, 8 -> 14 m (~25 deg)
            |                                            \\
            |                                         chamber E (14 m)
            |                                              |
            |                                              |  lower tunnel (14 m)
            |                                              |
    chamber A ==== J ==== main tunnel [clean stretch] ==== chamber B ==== east tunnel ==== shaft top
    (start/end)                                                                              |
                                                                       vertical shaft 14 -> 8 m
                                                                                             |
                                                                                       chamber F (14 m)
    (the shaft stands on chamber F; F is at the south end of the lower tunnel, under the shaft top)

The route (make_network.py) goes A -> J -> branch -> C -> corridor -> D -> down the inclined passage
-> E -> lower tunnel -> F -> up the shaft -> east tunnel -> B -> main tunnel (clean stretch) -> J -> A:
one big loop, closed where it started, with a self-similar stretch on the way home.
"""

from __future__ import annotations

import numpy as np

from cave_geometry import FLOOR, Noise3, ellipsoid, smin, smoothstep

Z1, Z2 = 8.0, 14.0                              # depth of level 1 and level 2 (m)
H = 0.08                                        # voxel size (m)
SX = 44.0                                       # x of the lower tunnel and of the shaft
CHAMBERS = dict(
    A=dict(c=(0.0, 0.0, Z1), r=(4.0, 3.4, 2.5)),
    B=dict(c=(34.0, 0.0, Z1), r=(3.8, 3.4, 2.6)),
    C=dict(c=(11.0, 18.5, Z1 - 0.3), r=(3.2, 3.0, 2.4)),
    D=dict(c=(31.0, 19.0, Z1), r=(3.4, 3.2, 2.5)),
    E=dict(c=(SX, 26.0, Z2), r=(3.8, 3.4, 2.7)),
    F=dict(c=(SX, 0.0, Z2), r=(3.4, 3.4, 2.5)),
)
# passages: polyline (x, y, z of the axis), half width a, half height b, "clean" (self-similar walls)
PASSAGES = dict(
    main=dict(pts=[(0.0, 0.0, Z1), (34.0, 0.0, Z1)], a=1.6, b=1.3),
    branch=dict(pts=[(11.0, 0.0, Z1), (11.0, 16.0, Z1 - 0.3)], a=1.4, b=1.2),
    corridor=dict(pts=[(11.0, 18.5, Z1 - 0.3), (17.0, 21.0, Z1 - 0.1), (24.0, 20.5, Z1), (31.0, 19.0, Z1)], a=1.4, b=1.2),
    incline=dict(pts=[(31.0, 19.0, Z1), (34.5, 21.0, Z1 + 1.0), (40.5, 24.4, Z2 - 0.6), (SX, 26.0, Z2)], a=1.4, b=1.3),
    lower=dict(pts=[(SX, 26.0, Z2), (SX + 0.8, 17.0, Z2 + 0.1), (SX - 0.6, 8.0, Z2 - 0.1), (SX, 0.0, Z2)], a=1.5, b=1.3),
    east=dict(pts=[(34.0, 0.0, Z1), (SX, 0.0, Z1)], a=1.5, b=1.3),
)
SHAFT = dict(x=SX, y=0.0, r=1.5, z_top=Z1 - 0.9, z_bot=Z2)          # vertical cylinder (radius r)
CLEAN = (14.5, 28.5)                            # x range of the self-similar stretch of the main tunnel
BOUNDS = ((-4.8, 48.6), (-4.3, 30.2), (Z1 - 3.4, Z2 + 3.0))
REGIONS = [  # name, x0, x1, y0, y1, z0, z1 (first match wins)
    ("chamber A (start)", -5, 3.5, -4, 4, 0, 20),
    ("shaft (vertical, 14 -> 8 m)", SX - 2.2, SX + 2.2, -2.2, 2.2, Z1 - 1.0, Z2 - 1.6),
    ("chamber F (14 m)", SX - 4, SX + 4, -4, 4, Z2 - 1.6, 20),
    ("chamber B", 30.5, 37.8, -4, 4, 0, 11),
    ("east tunnel", 37.8, SX - 2.2, -3, 3, 0, 11),
    ("CLEAN STRETCH (self-similar)", CLEAN[0], CLEAN[1], -2.5, 2.5, 0, 11),
    ("main tunnel", 3.5, 30.5, -3, 3, 0, 11),
    ("chamber C", 7, 15, 15.5, 23, 0, 11),
    ("side branch", 8.5, 13.5, 2, 15.5, 0, 11),
    ("chamber D", 27.5, 34.5, 15.5, 22.5, 0, 10.0),
    ("corridor (rock)", 13, 28, 17, 24, 0, 11),
    ("inclined passage (8 -> 14 m)", 33, 41.5, 18, 27, 0, 20),
    ("chamber E (14 m)", 40, 49, 22, 31, 11, 20),
    ("lower tunnel (14 m)", 40, 49, 3, 22, 11, 20),
]


def region(p):
    x, y, z = p
    for name, x0, x1, y0, y1, z0, z1 in REGIONS:
        if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1:
            return name
    return ""


def polyline_tube(p, pts, a, b):
    """Elliptic tube with a flat floor along a polyline: the lateral offset is measured horizontally,
    the vertical one from the axis depth interpolated along the segment (so a sloping passage keeps
    a level floor across and a sloping floor along)."""
    pts = np.asarray(pts, float)
    out = None
    for p0, p1 in zip(pts[:-1], pts[1:]):
        d = p1[:2] - p0[:2]
        L = np.linalg.norm(d)
        u = d / L
        rel = p[..., :2] - p0[:2]
        s = rel @ u
        lat = rel @ np.array([-u[1], u[0]])
        sc = np.clip(s / L, 0, 1)
        zc = p0[2] + sc * (p1[2] - p0[2])
        ver = p[..., 2] - zc
        e = np.sqrt((lat / a) ** 2 + (ver / b) ** 2)
        f = np.maximum((e - 1) * min(a, b), ver - FLOOR * b)
        f = np.maximum(f, np.maximum(-s - 0.3, s - L - 0.3))           # open ends overlap the neighbours
        out = f if out is None else smin(out, f, 0.4)
    return out


def shaft(p):
    r = np.hypot(p[..., 0] - SHAFT["x"], p[..., 1] - SHAFT["y"]) - SHAFT["r"]
    return np.maximum(r, np.maximum(SHAFT["z_top"] - p[..., 2], p[..., 2] - SHAFT["z_bot"]))


def rock_weight(p):
    """0 in the clean stretch of the main tunnel (level 1), 1 elsewhere."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    in_main = (np.abs(y) < 1.6 + 0.8) & (np.abs(z - Z1) < 3.0)
    clean = smoothstep(CLEAN[0] - 1.5, CLEAN[0], x) * (1 - smoothstep(CLEAN[1], CLEAN[1] + 1.5, x))
    return 1 - clean * in_main


class Field:
    def __init__(self, seed=1, corridor=None, clearance=0.85):
        self.corridor = None
        if corridor is not None:
            from scipy.spatial import cKDTree
            self.corridor = cKDTree(np.asarray(corridor))
        self.clearance = clearance
        self.rock = Noise3(seed, base=0.35)
        self.fine = Noise3(seed + 7, base=1.5, octaves=3)
        self.ring = Noise3(seed + 3, base=0.6, octaves=3, dims=2)       # (y, z) only: self-similar along x

    def __call__(self, p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        f = None
        for ps in PASSAGES.values():
            g = polyline_tube(p, ps["pts"], ps["a"], ps["b"])
            f = g if f is None else smin(f, g, 0.5)
        f = smin(f, shaft(p), 0.5)
        for c in CHAMBERS.values():
            f = smin(f, ellipsoid(p, c["c"], c["r"]), 0.8)
        w = rock_weight(p)
        q = p.reshape(-1, 3)
        n_rock = (0.30 * self.rock(q) + 0.07 * self.fine(q)).reshape(x.shape)
        n_ring = 0.05 * self.ring(np.stack([y, z], -1).reshape(-1, 2)).reshape(x.shape)
        in_tun = (np.abs(y) < 2.6) & (x > 3.5) & (x < 30.5) & (np.abs(z - Z1) < 3.0)
        amp = np.where(in_tun, 0.45, 1.0)
        f = f - (w * amp * n_rock + (1 - w) * n_ring)
        if self.corridor is not None:
            d, _ = self.corridor.query(q, distance_upper_bound=self.clearance + 1.0)
            d = np.where(np.isfinite(d), d, self.clearance + 1.0).reshape(x.shape)
            f = smin(f, d - self.clearance, 0.35)
        return f


def mesh_cave(field):
    """As cave_geometry.mesh_cave, with this module's bounds."""
    import cave_geometry as CG
    old = CG.BOUNDS, CG.H
    CG.BOUNDS, CG.H = BOUNDS, H
    try:
        return CG.mesh_cave(field)
    finally:
        CG.BOUNDS, CG.H = old


def split_material(V, F):
    """Faces in the clean stretch of the main tunnel (and the rest of the main tunnel) are mud, the rest rock."""
    c = V[F].mean(1)
    mud = (np.abs(c[:, 1]) < 1.6 + 0.9) & (c[:, 0] > 3.6) & (c[:, 0] < 30.4) & (np.abs(c[:, 2] - Z1) < 3.0) \
        & ~((np.abs(c[:, 0] - 11.0) < 1.4 + 1.2) & (c[:, 1] > 0.6))
    parts = {}
    for name, sel in (("tunnel", mud), ("rock", ~mud)):
        Fs = F[sel]
        used = np.unique(Fs)
        remap = -np.ones(len(V), int)
        remap[used] = np.arange(len(used))
        parts[name] = (used, remap[Fs])
    return parts
