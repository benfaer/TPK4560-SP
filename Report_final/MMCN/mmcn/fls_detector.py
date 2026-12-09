"""Echoes in the FLS images with SOCA-CFAR, and from image cells to points in the body frame.

An image has one column per beam (256 over 120 deg) and one row per range cell (608 over 9 m). The intensity is
in the red channel. A cell is a detection when it is stronger than alpha times the smaller of the mean of the
16 training cells nearer the sonar and the mean of the 16 farther out, with 4 guard cells on each side, and when
it is above the floor and beyond the minimum range. Every detection is kept. The points are thinned to one per
5 cm square.
"""

from pathlib import Path

import numpy as np

from . import config as C


def frames(run):
    """The times of the FLS frames and a function that reads frame i (BGR image)."""
    import cv2
    d = Path(run) / "FLS images"
    ts = sorted(d.glob("*timestamps.csv"))[0]
    a = np.genfromtxt(ts, delimiter=",", names=True, dtype=None, encoding=None)
    pre = ts.name[: -len("_timestamps.csv")]
    paths = [d / f"{pre}_{int(f):06d}.png" for f in a["frame"]]
    return np.asarray(a["t_s"], float), (lambda i: cv2.imread(str(paths[i]), cv2.IMREAD_UNCHANGED))


def to_points(r, beams, n_beams):
    """Range (m) and beam index -> points (x forward, y starboard) in the body frame. The echo is assumed to come
    from the middle of the beam, so only the horizontal part of the range is kept."""
    f = C.FLS
    b = f["bearing_sign"] * np.radians((beams + 0.5) / n_beams * f["fov_deg"] - f["fov_deg"] / 2)
    rh = r * np.cos(np.radians(f["pitch_deg"]))
    return f["lever"][:2][None, :] + rh[:, None] * np.column_stack([np.cos(b), np.sin(b)])


def cfar_points(img, fls_range):
    """SOCA-CFAR along each beam of one image, as points in the body frame."""
    c = C.CFAR
    guard, train = c["guard"], c["train"]
    A = (img[:, :, 2] if img.ndim == 3 else img).astype(np.float32)          # rows: range, columns: beams
    nb, nbeam = A.shape
    r_bin = (np.arange(nb) + 0.5) * fls_range / nb
    alpha = train * (c["pfa"] ** (-1.0 / train) - 1.0)
    s = np.vstack([np.zeros((1, nbeam), np.float32), np.cumsum(A, axis=0)])   # running sums along each beam
    i = np.arange(nb)
    lo0, lo1 = np.clip(i - guard - train, 0, nb), np.clip(i - guard, 0, nb)
    hi0, hi1 = np.clip(i + guard + 1, 0, nb), np.clip(i + guard + 1 + train, 0, nb)
    nlo, nhi = (lo1 - lo0)[:, None], (hi1 - hi0)[:, None]
    lead = np.where(nlo > 0, (s[lo1] - s[lo0]) / np.maximum(nlo, 1), np.inf)
    lag = np.where(nhi > 0, (s[hi1] - s[hi0]) / np.maximum(nhi, 1), np.inf)
    det = (A > alpha * np.minimum(lead, lag)) & (A > c["abs_thr"]) & (r_bin[:, None] >= c["min_range"])
    rows, cols = np.nonzero(det)
    if len(rows) == 0:
        return np.zeros((0, 2))
    order = np.lexsort((rows, cols))
    rows, cols = rows[order], cols[order]
    pts = to_points(r_bin[rows], cols, nbeam)
    if c["voxel"] and len(pts):
        q = np.floor(pts / c["voxel"]).astype(np.int64)
        _, u = np.unique(q, axis=0, return_index=True)
        pts = pts[np.sort(u)]
    return pts


def load_points(run, fls_range, cache=None):
    """CFAR points of every FLS frame: (t, [points of each frame]). The result is saved in `cache` (npz with t,
    lens and pts) and read from there the next time."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        off = np.r_[0, np.cumsum(z["lens"])]
        P = z["pts"]
        return z["t"], [P[off[i]:off[i + 1]] for i in range(len(z["lens"]))]
    t, get = frames(run)
    pts = [cfar_points(get(i), fls_range) for i in range(len(t))]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, t=t, lens=np.array([len(p) for p in pts]),
                            pts=np.vstack(pts) if pts else np.zeros((0, 2)))
    return t, pts
