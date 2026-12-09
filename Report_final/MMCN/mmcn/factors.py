"""Noise models and the custom factors of the graph.

    imu        r_p = (x_b - x_a) - Rz(psi_a) (v_a T + dp - Jp b_a),  r_v = v_b - v_a - (dv - Jv b_a)
    depth      r = z - z_meas
    rw         r = v_b - v_a                                   (random walk of a vector state)
    psi_drift  r = wrap(psi_b - psi_a - g_a T)                 (heading offset with a drift rate)
    relative   r = Rz(psi_a)^T (x_b - x_a) - d                 (translation of the camera or the FLS)
    heading    r = wrap(psi_b - psi_a - m)                     (heading change of the camera or the FLS)

All factors have analytic Jacobians.
"""

import gtsam
import numpy as np

from .geometry import drz, rz, wrap, wrap_mod


def _vec(values, key):
    return np.asarray(values.atVector(key), float)


def _pt(values, key):
    return np.asarray(values.atPoint3(key), float)


# --------------------------------------------------------------------------- noise models
def iso(dim, sigma):
    return gtsam.noiseModel.Isotropic.Sigma(dim, float(sigma))


def diag(sigmas):
    return gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sigmas, float))


def cov(C):
    return gtsam.noiseModel.Gaussian.Covariance(np.asarray(C, float))


def robust(noise, k=1.345):
    """Huber kernel, threshold k standard deviations."""
    return gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(k), noise)


# --------------------------------------------------------------------------- backbone
def imu(xa, xb, va, vb, ha, ba, pre, noise):
    """Preintegrated accelerations between two consecutive states (pre: backbone.ImuPreintegration)."""
    dp, dv, Jp, Jv, T = pre.dp.copy(), pre.dv.copy(), pre.Jp.copy(), pre.Jv.copy(), pre.T

    def err(this, values, Hs):
        pa, pb = np.asarray(values.atPoint3(xa)), np.asarray(values.atPoint3(xb))
        v_a, v_b = np.asarray(values.atVector(va)), np.asarray(values.atVector(vb))
        psi = float(values.atVector(ha)[0])
        b = np.asarray(values.atVector(ba))
        u = v_a * T + dp - Jp @ b
        R = rz(psi)
        rp = (pb - pa) - R @ u
        rv = v_b - v_a - (dv - Jv @ b)
        if Hs is not None:
            Z, I = np.zeros((3, 3)), np.eye(3)
            Hs[0] = np.vstack([-I, Z])                                  # x_a
            Hs[1] = np.vstack([I, Z])                                   # x_b
            Hs[2] = np.vstack([-R * T, -I])                             # v_a
            Hs[3] = np.vstack([Z, I])                                   # v_b
            Hs[4] = np.vstack([(-drz(psi) @ u).reshape(3, 1), np.zeros((3, 1))])   # psi_a
            Hs[5] = np.vstack([R @ Jp, Jv])                             # b_a
        return np.r_[rp, rv]
    return gtsam.CustomFactor(noise, [xa, xb, va, vb, ha, ba], err)


def imu_noise(T, q):
    """Covariance of (r_p, r_v) for white acceleration noise with power spectral density q per axis."""
    C = np.zeros((6, 6))
    C[:3, :3] = np.eye(3) * q * T ** 3 / 3
    C[:3, 3:] = C[3:, :3] = np.eye(3) * q * T ** 2 / 2
    C[3:, 3:] = np.eye(3) * q * T
    return cov(C + np.eye(6) * 1e-10)


def depth(kx, z, sigma):
    def err(this, values, Hs):
        x = _pt(values, kx)
        if Hs is not None:
            Hs[0] = np.array([[0.0, 0.0, 1.0]])
        return np.array([x[2] - z])
    return gtsam.CustomFactor(iso(1, sigma), [kx], err)


def rw(ka, kb, noise):
    """Random walk between two vector states."""
    def err(this, values, Hs):
        va, vb = _vec(values, ka), _vec(values, kb)
        r = vb - va
        if Hs is not None:
            n = len(va)
            Hs[0] = -np.eye(n)
            Hs[1] = np.eye(n)
        return r
    return gtsam.CustomFactor(noise, [ka, kb], err)


def psi_drift(ka, kb, kg, dt, noise):
    """Heading offset with a drift rate: psi_b - psi_a - g_a dt = 0 (wrapped)."""
    def err(this, values, Hs):
        pa, pb, g = _vec(values, ka), _vec(values, kb), _vec(values, kg)
        r = wrap(pb - pa - g * dt)
        if Hs is not None:
            Hs[0] = -np.eye(1)
            Hs[1] = np.eye(1)
            Hs[2] = -dt * np.eye(1)
        return r
    return gtsam.CustomFactor(noise, [ka, kb, kg], err)


# --------------------------------------------------------------------------- managers
def relative(ka, kb, kh, d, noise):
    """Rz(psi_a)^T (x_b - x_a) - d = 0, with d the measured translation in the AHRS frame at a."""
    d = np.asarray(d, float)

    def err(this, values, Hs):
        a, b = np.asarray(values.atPoint3(ka)), np.asarray(values.atPoint3(kb))
        psi = float(values.atVector(kh)[0])
        R = rz(psi)
        u = b - a
        if Hs is not None:
            Hs[0] = -R.T
            Hs[1] = R.T
            Hs[2] = (drz(psi).T @ u).reshape(3, 1)
        return R.T @ u - d
    return gtsam.CustomFactor(noise, [ka, kb, kh], err)


def heading(ka, kb, m, noise):
    """psi_b - psi_a = m (wrapped), with m the measured turn minus the turn the AHRS reports."""
    def err(this, values, Hs):
        a, b = values.atVector(ka), values.atVector(kb)
        r = np.array([wrap_mod(b[0] - a[0] - m)])
        if Hs is not None:
            Hs[0] = -np.eye(1)
            Hs[1] = np.eye(1)
        return r
    return gtsam.CustomFactor(noise, [ka, kb], err)
