"""
Cave Hall (06.11.2026, from the author's sketch): Cave Tunnel's start, extended. Same building blocks as
cave_geometry.py / network_geometry.py (implicit surface, marching cubes, objects), so the other scenes
are unchanged.

Top view (world: x east, y north, z down), one level at 8 m:

                 chamber C                     +--------------------------------+
                     |                         |         the HALL               |
                     |  side branch            |  (open room ~21 x 23 m,        |
                     |                         |   floor ~3 m below the ROV,    |
    chamber A ====== J ===== main tunnel [clean, self-similar] ===== V           |
    (start/end)          \\                     /   vestibule V +------+        |
                          \\  curved lower     /                      |  south |
                           \\   tunnel (rock) /                       |  wing  |
                             -------------                            +--------+

The main tunnel runs along y = 0 from A to the vestibule V (x ~ 38) that opens into the hall (north-east)
and into its south wing. A curved lower tunnel leaves the main tunnel at x ~ 15.5, swings south under the
clean stretch (to y ~ -11) and comes back up into V: the rock between them is an island whose north side is
the clean stretch's south wall.

Route (make_hall.py): A -> side branch -> C (turn) -> back to the main tunnel -> east through the clean stretch
-> V -> a loop round the hall (along the west and north walls, a turn in the middle, back down the east side)
-> down the south wing and back up its west side -> V -> west through the curved lower tunnel -> main tunnel
-> A.
"""

from __future__ import annotations

import numpy as np

from cave_geometry import FLOOR, Noise3, smin, smoothstep

Z1 = 8.0
H = 0.08                                        # voxel size (m)
JX = 11.0                                       # side branch (as Cave Tunnel)
CLEAN = (22.5, 33.5)                            # x range of the self-similar stretch of the main tunnel
CHAMBERS = dict(
    A=dict(c=(0.0, 0.0, Z1), r=(4.0, 3.4, 2.5)),
    C=dict(c=(JX, 18.5, Z1 - 0.3), r=(3.2, 3.0, 2.4)),
)
# large rooms: radial-distance blobs (better wall distance than ellipsoid() for very unequal radii)
ROOMS = dict(
    V=dict(c=(39.5, -0.8, Z1), r=(3.8, 3.2, 2.5)),             # vestibule, where main tunnel + curve open up
    hall=dict(c=(40.5, 12.5, Z1 + 0.5), r=(11.0, 11.5, 3.2)),  # the open hall
    wing=dict(c=(46.0, -8.0, Z1 + 0.4), r=(5.5, 12.5, 3.0)),   # its south wing
)
CURVE = [(15.5, -0.6, Z1), (17.0, -2.6, Z1), (19.6, -7.4, Z1 + 0.15), (23.5, -10.6, Z1 + 0.25),
         (28.5, -10.6, Z1 + 0.25), (32.7, -8.0, Z1 + 0.15), (35.5, -4.5, Z1), (37.8, -2.0, Z1)]
PASSAGES = dict(
    main=dict(pts=[(0.0, 0.0, Z1), (38.5, 0.0, Z1)], a=1.6, b=1.3),
    branch=dict(pts=[(JX, 0.0, Z1), (JX, 16.0, Z1 - 0.3)], a=1.4, b=1.2),
    curve=dict(pts=CURVE, a=1.8, b=1.4),
)
BOUNDS = ((-4.8, 53.0), (-21.8, 25.2), (Z1 - 3.8, Z1 + 3.6))
REGIONS = [  # name, x0, x1, y0, y1 (first match wins)
    ("chamber A (start)", -5, 3.5, -4, 4),
    ("chamber C", 7, 15, 15.5, 23),
    ("side branch", 8.5, 13.5, 2, 15.5),
    ("CLEAN STRETCH (self-similar)", CLEAN[0], CLEAN[1], -1.9, 1.9),
    ("main tunnel", 3.5, 37.0, -1.9, 1.9),
    ("curved lower tunnel (rock)", 14.5, 37.0, -13.5, -1.9),
    ("vestibule", 35.5, 43.5, -3.6, 1.9),
    ("south wing", 40.0, 53.0, -22, -3.6),
    ("hall", 28.0, 53.0, 1.9, 25),
]


def region(p):
    x, y = p[0], p[1]
    for name, x0, x1, y0, y1 in REGIONS:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return name
    return ""


def blob(p, c, r):
    """Ellipsoid with a flat floor; the value is the distance along the ray from the centre, so walls far
    from the centre are not compressed (as (e - 1) * min(r) would do for a 23 x 6 m room)."""
    d = p - np.asarray(c)
    e = np.linalg.norm(d / np.asarray(r), axis=-1)
    f = np.linalg.norm(d, axis=-1) * (1 - 1 / np.maximum(e, 1e-6))
    return np.maximum(f, d[..., 2] - FLOOR * r[2])


def polyline_tube(p, pts, a, b):
    import network_geometry as NG
    return NG.polyline_tube(p, pts, a, b)


def rock_weight(p):
    """0 in the clean stretch of the main tunnel, 1 elsewhere."""
    x, y = p[..., 0], p[..., 1]
    in_main = (np.abs(y) < 1.6 + 0.8)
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
        from cave_geometry import ellipsoid
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        f = None
        for ps in PASSAGES.values():
            g = polyline_tube(p, ps["pts"], ps["a"], ps["b"])
            f = g if f is None else smin(f, g, 0.5)
        for c in CHAMBERS.values():
            f = smin(f, ellipsoid(p, c["c"], c["r"]), 0.8)
        for c in ROOMS.values():
            f = smin(f, blob(p, c["c"], c["r"]), 1.0)
        w = rock_weight(p)
        q = p.reshape(-1, 3)
        n_rock = (0.30 * self.rock(q) + 0.07 * self.fine(q)).reshape(x.shape)
        n_ring = 0.05 * self.ring(np.stack([y, z], -1).reshape(-1, 2)).reshape(x.shape)
        in_tun = (np.abs(y) < 2.6) & (x > 3.5) & (x < 36.0)
        amp = np.where(in_tun, 0.45, 1.0)
        f = f - (w * amp * n_rock + (1 - w) * n_ring)
        if self.corridor is not None:
            d, _ = self.corridor.query(q, distance_upper_bound=self.clearance + 1.0)
            d = np.where(np.isfinite(d), d, self.clearance + 1.0).reshape(x.shape)
            f = smin(f, d - self.clearance, 0.35)
        return f


def mesh_cave(field):
    import cave_geometry as CG
    old = CG.BOUNDS, CG.H
    CG.BOUNDS, CG.H = BOUNDS, H
    try:
        return CG.mesh_cave(field)
    finally:
        CG.BOUNDS, CG.H = old


def split_material(V, F):
    """Faces of the main tunnel between the chambers are mud (as in Cave Tunnel), the rest rock."""
    c = V[F].mean(1)
    mud = (np.abs(c[:, 1]) < 1.6 + 0.9) & (c[:, 0] > 3.6) & (c[:, 0] < 35.5) \
        & ~((np.abs(c[:, 0] - JX) < 1.4 + 1.2) & (c[:, 1] > 0.6)) & ~((c[:, 0] < 19.0) & (c[:, 1] < -1.2))
    parts = {}
    for name, sel in (("tunnel", mud), ("rock", ~mud)):
        Fs = F[sel]
        used = np.unique(Fs)
        remap = -np.ones(len(V), int)
        remap[used] = np.arange(len(used))
        parts[name] = (used, remap[Fs])
    return parts
