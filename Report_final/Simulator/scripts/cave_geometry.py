"""
Cave geometry as an implicit surface (signed field, negative inside the cave), meshed with
marching cubes, plus the objects that make it look like a real cave.

Layout (world frame: x, y horizontal, z down; the main tunnel runs along +x at depth Z0):

                                chamber C
                                    |
                                    |  side branch (along +y, perpendicular to the main tunnel)
                                    |
    chamber A ===================== + ========= main tunnel ========= chamber B
    (start/end)                junction x = JX        clean stretch     (turn)

The "clean stretch" of the main tunnel (CLEAN) is kept self-similar along x (wall roughness that
depends only on y and z, no objects): MIMOSA's degenerate tunnel. Everywhere else the walls are
rough rock and there are stalactites, stalagmites, boulders, rubble and wall ledges.
"""

from __future__ import annotations

import numpy as np

Z0 = 8.0
FLOOR = 0.72                                   # flat floor at this fraction of the half height
MAIN = dict(x0=0.0, x1=34.0, a=1.6, b=1.3)     # main tunnel: x range, half width (y), half height (z)
JX = 11.0                                       # junction of the side branch
BRANCH = dict(y0=0.0, y1=16.0, a=1.4, b=1.2)   # side branch along +y at x = JX
CHAMBERS = dict(A=dict(c=(0.0, 0.0, Z0), r=(4.0, 3.4, 2.5)),
                B=dict(c=(34.0, 0.0, Z0), r=(4.0, 3.6, 2.7)),
                C=dict(c=(JX, 18.5, Z0 - 0.3), r=(3.2, 3.0, 2.4)))
CLEAN = (14.5, 28.5)                            # x range of the self-similar stretch
H = 0.08                                        # voxel size (m)
BOUNDS = ((-4.8, 38.8), (-4.3, 22.3), (Z0 - 3.4, Z0 + 2.6))


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


class Noise3:
    """Smooth noise: a sum of random plane waves over a few octaves (about unit variance)."""

    def __init__(self, seed, base=0.5, octaves=4, per=10, dims=3):
        rng = np.random.default_rng(seed)
        k, a, ph = [], [], []
        for o in range(octaves):
            f = base * 2 ** o
            d = rng.normal(size=(per, dims))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            k.append(d * f * 2 * np.pi * rng.uniform(0.8, 1.25, (per, 1)))
            a.append(np.full(per, 0.5 ** o))
            ph.append(rng.uniform(0, 2 * np.pi, per))
        self.k, self.a, self.ph = np.vstack(k), np.concatenate(a), np.concatenate(ph)
        self.norm = 1.0 / np.sqrt(0.5 * np.sum(self.a ** 2))

    def __call__(self, p):
        return (np.sin(p @ self.k.T + self.ph) @ self.a) * self.norm


def tube(lat, ver, a, b):
    """Field of an elliptic tube with a flat floor (lat, ver: offsets from the axis; ver > 0 down)."""
    e = np.sqrt((lat / a) ** 2 + (ver / b) ** 2)
    return np.maximum((e - 1) * min(a, b), ver - FLOOR * b)


def ellipsoid(p, c, r):
    q = (p - np.asarray(c)) / np.asarray(r)
    e = np.linalg.norm(q, axis=-1)
    return np.maximum((e - 1) * min(r), (p[..., 2] - c[2]) - FLOOR * r[2])


def rock_weight(p):
    """0 in the clean stretch of the main tunnel, 1 in rock (chambers, branch, rest of the tunnel)."""
    x, y = p[..., 0], p[..., 1]
    in_main = (np.abs(y) < MAIN["a"] + 0.8)
    clean = smoothstep(CLEAN[0] - 1.5, CLEAN[0], x) * (1 - smoothstep(CLEAN[1], CLEAN[1] + 1.5, x))
    return 1 - clean * in_main


class Field:
    def __init__(self, seed=1, tunnel_var=0.0, corridor=None, clearance=0.85):
        """corridor: points along the trajectory (n,3); the cave is carved to at least `clearance`
        around them, so the noise can never close in on the vehicle."""
        self.corridor = None
        if corridor is not None:
            from scipy.spatial import cKDTree
            self.corridor = cKDTree(np.asarray(corridor))
        self.clearance = clearance
        self.rock = Noise3(seed, base=0.35)
        self.fine = Noise3(seed + 7, base=1.5, octaves=3)
        self.ring = Noise3(seed + 3, base=0.6, octaves=3, dims=2)       # depends on (y, z) only
        self.var = Noise3(seed + 11, base=0.15, octaves=2)
        self.tunnel_var = tunnel_var

    def __call__(self, p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        main = tube(y, z - Z0, MAIN["a"], MAIN["b"])
        main = np.maximum(main, np.maximum(MAIN["x0"] - x, x - MAIN["x1"]))
        br = tube(x - JX, z - (Z0 - 0.3 * smoothstep(0, BRANCH["y1"], y)), BRANCH["a"], BRANCH["b"])
        br = np.maximum(br, np.maximum(BRANCH["y0"] - y, y - BRANCH["y1"]))
        f = smin(main, br, 0.5)
        for c in CHAMBERS.values():
            f = smin(f, ellipsoid(p, c["c"], c["r"]), 0.8)
        w = rock_weight(p)
        q = p.reshape(-1, 3)
        n_rock = (0.30 * self.rock(q) + 0.07 * self.fine(q)).reshape(x.shape)
        n_ring = 0.05 * self.ring(np.stack([y, z], -1).reshape(-1, 2)).reshape(x.shape)
        if self.tunnel_var > 0:
            n_ring = n_ring + self.tunnel_var * self.var(q).reshape(x.shape)
        # smaller roughness in the main tunnel outside the chambers, large in chambers and branch
        in_tun = (np.abs(y) < MAIN["a"] + 1.0) & (x > 3.5) & (x < 30.5)
        amp = np.where(in_tun, 0.45, 1.0)
        f = f - (w * amp * n_rock + (1 - w) * n_ring)
        if self.corridor is not None:
            d, _ = self.corridor.query(q, distance_upper_bound=self.clearance + 1.0)
            d = np.where(np.isfinite(d), d, self.clearance + 1.0).reshape(x.shape)
            f = smin(f, d - self.clearance, 0.35)
        return f


def mesh_cave(field):
    from skimage.measure import marching_cubes
    xs = np.arange(BOUNDS[0][0], BOUNDS[0][1] + 1e-9, H)
    ys = np.arange(BOUNDS[1][0], BOUNDS[1][1] + 1e-9, H)
    zs = np.arange(BOUNDS[2][0], BOUNDS[2][1] + 1e-9, H)
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    for i, x in enumerate(xs):
        p = np.stack([np.full_like(Y, x), Y, Z], -1)
        vol[i] = field(p)
    vol[0], vol[-1], vol[:, 0], vol[:, -1], vol[:, :, 0], vol[:, :, -1] = 1, 1, 1, 1, 1, 1   # closed
    V, F, Nmc, _ = marching_cubes(vol, level=0.0, spacing=(H, H, H))
    V = V + np.array([xs[0], ys[0], zs[0]])
    # keep the largest connected surface (drops small noise bubbles)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    n, lab = connected_components(g, directed=False)
    keep_lab = np.bincount(lab).argmax()
    keep_v = lab == keep_lab
    F = F[keep_v[F[:, 0]]]
    remap = -np.ones(len(V), int)
    remap[keep_v] = np.arange(keep_v.sum())
    V, Nmc, F = V[keep_v], Nmc[keep_v], remap[F]
    # skimage (gradient_direction="descent") already gives normals towards the lower values, i.e. into the
    # cave (the field is negative inside). Negating them (as before 15.10.2026) made the walls face the rock:
    # the camera did not show it (both sides drawn), but the sonars (n.v from the normal buffer) got no echo.
    N_in = Nmc / np.maximum(np.linalg.norm(Nmc, axis=1, keepdims=True), 1e-12)   # into the cave
    return V, F, N_in, n


def split_material(V, F):
    """Faces in the main tunnel (between the chambers) are mud, the rest rock."""
    c = V[F].mean(1)
    mud = (np.abs(c[:, 1]) < MAIN["a"] + 0.9) & (c[:, 0] > 3.6) & (c[:, 0] < 30.4) \
        & ~((np.abs(c[:, 0] - JX) < BRANCH["a"] + 1.2) & (c[:, 1] > 0.6))
    parts = {}
    for name, sel in (("tunnel", mud), ("rock", ~mud)):
        Fs = F[sel]
        used = np.unique(Fs)
        remap = -np.ones(len(V), int)
        remap[used] = np.arange(len(used))
        parts[name] = (used, remap[Fs])
    return parts


# ---------------------------------------------------------------- objects
def icosphere(n_sub=2):
    t = (1 + 5 ** 0.5) / 2
    V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(n_sub):
        cache, F2 = {}, []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = V[i] + V[j]
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        F = F2
    return np.array(V), np.array(F)


def cone(n_seg=10, n_ring=6):
    """Unit cone along +z: base radius 1 at z = 0, tip at z = 1 (closed base)."""
    V, F = [], []
    for i in range(n_ring):
        h = i / (n_ring - 1)
        r = (1 - h) ** 1.3
        for j in range(n_seg):
            a = 2 * np.pi * j / n_seg
            V.append([r * np.cos(a), r * np.sin(a), h])
    for i in range(n_ring - 1):
        for j in range(n_seg):
            a, b = i * n_seg + j, i * n_seg + (j + 1) % n_seg
            c, d = a + n_seg, b + n_seg
            F += [[a, b, c], [b, d, c]]
    base = len(V)
    V.append([0, 0, 0])
    F += [[base, (j + 1) % n_seg, j] for j in range(n_seg)]
    return np.array(V, float), np.array(F)


def frame_from(n):
    """Rotation with third column = n."""
    n = n / np.linalg.norm(n)
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, t); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return np.column_stack([u, v, n])


def place_objects(V, N, traj_xyz, seed=5, density=1.0):
    """Stalactites, stalagmites, boulders, rubble and wall ledges on the cave surface.
    Returns V, F, N (outward) of all objects and a list of (kind, centre, size)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    tr = cKDTree(traj_xyz)
    ico1, ico1f = icosphere(1)
    ico2, ico2f = icosphere(2)
    cn, cnf = cone()
    noise = Noise3(seed + 1, base=1.2, octaves=3)
    w = rock_weight(V)
    nz = N[:, 2]                                  # inward normal, z down: ceiling n_z > 0, floor n_z < 0
    ceiling = np.nonzero((nz > 0.75) & (w > 0.5))[0]
    floor = np.nonzero((nz < -0.8) & (w > 0.5))[0]
    wall = np.nonzero((np.abs(nz) < 0.35) & (w > 0.5))[0]
    specs = [  # kind, candidates, count, size range
        ("stalactite", ceiling, int(170 * density), (0.15, 0.7)),
        ("stalagmite", floor, int(70 * density), (0.12, 0.45)),
        ("boulder", floor, int(55 * density), (0.2, 0.6)),
        ("rubble", floor, int(320 * density), (0.04, 0.14)),
        ("ledge", wall, int(160 * density), (0.15, 0.45)),
    ]
    Vs, Fs, info, off = [], [], [], 0
    centres, radii = [], []
    for kind, cand, count, (lo, hi) in specs:
        k, tries = 0, 0
        while k < count and tries < count * 30 and len(cand):
            tries += 1
            i = cand[rng.integers(len(cand))]
            p, n = V[i], N[i]
            s = rng.uniform(lo, hi) ** 1.0
            if kind == "stalactite":
                L = s; r = rng.uniform(0.12, 0.25) * L
                R = frame_from(np.array([0, 0, 1.0]) + rng.normal(0, 0.08, 3))      # hanging down (z down)
                ov = (cn * [r, r, L]) @ R.T + p - n * 0.05 * L
                ofs, ext = cnf, L
            elif kind == "stalagmite":
                L = s; r = rng.uniform(0.18, 0.35) * L
                R = frame_from(np.array([0, 0, -1.0]) + rng.normal(0, 0.08, 3))     # standing up
                ov = (cn * [r, r, L]) @ R.T + p - n * 0.05 * L
                ofs, ext = cnf, L
            elif kind in ("boulder", "rubble"):
                base, bf = (ico2, ico2f) if kind == "boulder" else (ico1, ico1f)
                sc = np.array([rng.uniform(0.9, 1.4), rng.uniform(0.8, 1.2), rng.uniform(0.5, 0.85)]) * s
                R = frame_from(np.array([0, 0, -1.0]) + rng.normal(0, 0.15, 3))
                pts = base * sc * (1 + 0.22 * noise(base * 2 + rng.normal(size=3) * 5)[:, None])
                ov = pts @ R.T + p + n * 0.45 * sc[2]
                ofs, ext = bf, sc.max()
            else:                                                                   # ledge on a wall
                sc = np.array([rng.uniform(1.0, 2.2), rng.uniform(0.5, 1.0), rng.uniform(0.35, 0.6)]) * s
                R = frame_from(n + rng.normal(0, 0.2, 3))
                pts = ico1 * sc * (1 + 0.2 * noise(ico1 * 2 + rng.normal(size=3) * 5)[:, None])
                ov = pts @ R.T + p + n * 0.1 * sc[2]
                ofs, ext = ico1f, sc.max()
            # keep clear of the trajectory (vehicle radius ~0.35 m + margin) and of other objects
            d, _ = tr.query(ov)
            if d.min() < 0.6:
                continue
            c = ov.mean(0)
            if centres:
                dc = np.linalg.norm(np.array(centres) - c, axis=1)
                if np.any(dc < 0.8 * (np.array(radii) + ext)):
                    continue
            Vs.append(ov); Fs.append(ofs + off); off += len(ov)
            centres.append(c); radii.append(ext); info.append((kind, c, ext))
            k += 1
    V_o, F_o = np.vstack(Vs), np.vstack(Fs)
    # outward normals (per object: away from its centre)
    owner = np.repeat(np.arange(len(Vs)), [len(v) for v in Vs])
    C = np.array(centres)[owner]
    fn = np.cross(V_o[F_o[:, 1]] - V_o[F_o[:, 0]], V_o[F_o[:, 2]] - V_o[F_o[:, 0]])
    N_o = np.zeros_like(V_o)
    for j in range(3):
        np.add.at(N_o, F_o[:, j], fn)
    N_o /= np.maximum(np.linalg.norm(N_o, axis=1, keepdims=True), 1e-12)
    flip = np.sum(N_o * (V_o - C), 1) < 0
    N_o[flip] *= -1
    return V_o, F_o, N_o, info
