"""2-D scan registration: wall normals, trimmed point-to-line ICP with a Cauchy weight, and the information of
a registration with its degenerate directions."""

import numpy as np

from . import config as C
from .geometry import rz2, wrap_mod


def normals(Q, k=9, max_ratio=0.2):
    """Normal of the wall at each map point, from its k nearest neighbours; good where they lie on a line."""
    D = ((Q[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(D, 1)[:, :k]
    N = np.zeros_like(Q)
    good = np.zeros(len(Q), bool)
    for i, nb in enumerate(idx):
        P = Q[nb] - Q[nb].mean(0)
        w, V = np.linalg.eigh(P.T @ P)
        if w[1] > 1e-6 and w[0] / w[1] < max_ratio and np.sqrt(D[i, nb[-1]]) < 0.6:
            N[i], good[i] = V[:, 0], True
    return N, good


def icp(P, Q, theta0, t0, sigma):
    """Register the scan P to the map Q, q = R(theta) p + t. In each iteration only the 70 % of the matches with
    the smallest residual are kept, and the matching distance shrinks from 0.4 m to 0.1 m. Returns None when
    there is too little to match."""
    c = C.ICP
    Nq, gq = normals(Q)
    Q, Nq = Q[gq], Nq[gq]
    if len(Q) < c["min_map_points"]:
        return None
    th, t = float(theta0), np.asarray(t0, float).copy()
    dmax = c["dmax"]
    for it in range(c["iters"]):
        R = rz2(th)
        Ps = P @ R.T + t
        D = ((Ps[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
        j = np.argmin(D, 1)
        d = np.sqrt(D[np.arange(len(P)), j])
        e_all = np.einsum("ij,ij->i", Nq[j], Ps - Q[j])
        m = d < dmax
        if m.sum() < c["min_matches"]:
            return None
        cut = np.quantile(np.abs(e_all[m]), c["trim"])
        m &= np.abs(e_all) <= cut
        n, p = Nq[j[m]], P[m]
        e = e_all[m]
        dRp = p @ np.array([[-np.sin(th), np.cos(th)], [-np.cos(th), -np.sin(th)]])   # d(R p) / d theta
        J = np.column_stack([n[:, 0], n[:, 1], np.einsum("ij,ij->i", n, dRp)])
        w = 1.0 / (1.0 + (e / sigma) ** 2)                                                # Cauchy weight
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ e
        lam = 1e-4 * np.trace(H) + 1e-9
        dx = -np.linalg.solve(H + lam * np.eye(3), g)
        t += dx[:2]
        th += dx[2]
        dmax = max(c["dmin"], dmax * c["shrink"])
        if np.linalg.norm(dx[:2]) < 1e-4 and abs(dx[2]) < 1e-5 and it > 5:
            break
    near = d < 0.2                                       # share of the scan within 20 cm of the map
    return dict(theta=wrap_mod(th), t=t, H=H, n=int(m.sum()), med=float(np.median(np.abs(e))),
                overlap=float(near.mean()), J=J, w=w)


def information(res, sigma, corr, deg_thr, t_floor, th_floor_deg):
    """Covariance of the translation (2x2) and sigma of the heading from the ICP information. A translation
    direction whose normalised eigenvalue is below deg_thr is degenerate and gets a huge variance, so the
    other sensors decide along it. Returns (C, s_theta, eigenvalues, eigenvectors)."""
    J, w = res["J"], res["w"]
    Ht = (J[:, :2] * w[:, None]).T @ J[:, :2]
    lam, V = np.linalg.eigh(Ht / max(w.sum(), 1.0))           # eigenvalues sum to one
    n_eff = max(w.sum() / corr, 1.0)
    s = np.where(lam > deg_thr, sigma / np.sqrt(n_eff * np.maximum(lam, 1e-9)), 100.0)
    s = np.maximum(s, t_floor)
    Cov = V @ np.diag(s ** 2) @ V.T
    H = res["H"] / sigma ** 2 / corr
    Htt = H[:2, :2] + np.eye(2) * 1e-9                         # heading: Schur complement over the translation
    h_th = H[2, 2] - H[2, :2] @ np.linalg.solve(Htt, H[:2, 2])
    s_th = max(1.0 / np.sqrt(max(h_th, 1e-12)), np.radians(th_floor_deg))
    return Cov, s_th, lam, V
