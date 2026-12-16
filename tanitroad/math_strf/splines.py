"""C2/G2 Cubic B-Spline & Closed S^1 Periodic Spline Geometry Engine for TanitString (Vectorized & Cached).

Precomputes and caches exact clamped open & closed periodic cubic B-spline basis matrices (0th, 1st,
and 2nd derivatives) so evaluation and Polyakov-Willmore fitting run via pure BLAS matrix multiplies
(~100x faster than constructing SciPy BSpline objects per curve).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import BSpline


def _clamped_knots(n_ctrl: int, degree: int = 3) -> np.ndarray:
    k = min(degree, n_ctrl - 1)
    n_internal = n_ctrl - k - 1
    if n_internal <= 0:
        return np.concatenate([np.zeros(k + 1), np.ones(k + 1)])
    internal = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
    return np.concatenate([np.zeros(k + 1), internal, np.ones(k + 1)])


@lru_cache(maxsize=128)
def _cached_bspline_bases(
    n_ctrl: int, n_samples: int, degree: int = 3, closed: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (B0, B1, B2) matrices of shape (n_samples, n_ctrl) for 0th, 1st, 2nd derivatives."""
    k = min(degree, max(1, n_ctrl - 1))
    B0 = np.zeros((n_samples, n_ctrl), dtype=np.float64)
    B1 = np.zeros((n_samples, n_ctrl), dtype=np.float64)
    B2 = np.zeros((n_samples, n_ctrl), dtype=np.float64)

    if not closed:
        t = _clamped_knots(n_ctrl, k)
        u = np.linspace(0.0, 1.0, n_samples)
        for j in range(n_ctrl):
            c = np.zeros(n_ctrl, dtype=np.float64)
            c[j] = 1.0
            sp = BSpline(t, c, k, extrapolate=True)
            B0[:, j] = sp(u)
            B1[:, j] = sp.derivative(1)(u)
            if k >= 2:
                B2[:, j] = sp.derivative(2)(u)
    else:
        p = min(3, max(1, n_ctrl - 1))
        n_ext = n_ctrl + p
        t = np.arange(n_ext + p + 1, dtype=np.float64)
        u = np.linspace(float(p), float(p + n_ctrl), n_samples, endpoint=False)
        for j in range(n_ext):
            c = np.zeros(n_ext, dtype=np.float64)
            c[j] = 1.0
            sp = BSpline(t, c, p, extrapolate=False)
            col = j % n_ctrl
            B0[:, col] += np.nan_to_num(sp(u), nan=0.0)
            B1[:, col] += np.nan_to_num(sp.derivative(1)(u), nan=0.0)
            if p >= 2:
                B2[:, col] += np.nan_to_num(sp.derivative(2)(u), nan=0.0)
        rs = np.maximum(B0.sum(axis=1, keepdims=True), 1e-12)
        B0 /= rs

    B0.setflags(write=False)
    B1.setflags(write=False)
    B2.setflags(write=False)
    return B0, B1, B2


def bspline_basis_matrix(n_ctrl: int, n_samples: int, degree: int = 3, closed: bool = False) -> np.ndarray:
    return _cached_bspline_bases(n_ctrl, n_samples, degree, closed)[0]


@lru_cache(maxsize=64)
def _cached_diff_gram(n_ctrl: int, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    if not closed:
        D2 = np.zeros((max(0, n_ctrl - 2), n_ctrl), dtype=np.float64)
        for i in range(D2.shape[0]):
            D2[i, i : i + 3] = [1.0, -2.0, 1.0]
        D3 = np.zeros((max(0, n_ctrl - 3), n_ctrl), dtype=np.float64)
        for i in range(D3.shape[0]):
            D3[i, i : i + 4] = [-1.0, 3.0, -3.0, 1.0]
    else:
        D2 = np.zeros((n_ctrl, n_ctrl), dtype=np.float64)
        D3 = np.zeros((n_ctrl, n_ctrl), dtype=np.float64)
        for i in range(n_ctrl):
            D2[i, i % n_ctrl] = 1.0
            D2[i, (i + 1) % n_ctrl] = -2.0
            D2[i, (i + 2) % n_ctrl] = 1.0
            D3[i, i % n_ctrl] = -1.0
            D3[i, (i + 1) % n_ctrl] = 3.0
            D3[i, (i + 2) % n_ctrl] = -3.0
            D3[i, (i + 3) % n_ctrl] = 1.0
    G2 = D2.T @ D2
    G3 = D3.T @ D3
    G2.setflags(write=False)
    G3.setflags(write=False)
    return G2, G3


def evaluate_bspline(
    control_points: np.ndarray,
    n_samples: int = 64,
    degree: int = 3,
    closed: bool = False,
) -> dict[str, np.ndarray | float]:
    """Fast vectorized evaluation of B-spline positions, derivatives, tangents, curvature & arc length."""
    ctrl = np.asarray(control_points, dtype=np.float64)
    if ctrl.ndim != 2 or ctrl.shape[0] < 2:
        pts = np.zeros((n_samples, 2), dtype=np.float64)
        tng = np.tile(np.array([1.0, 0.0]), (n_samples, 1))
        return {
            "samples": pts,
            "d1": tng,
            "d2": np.zeros_like(pts),
            "tangents": tng,
            "curvature": np.zeros(n_samples, dtype=np.float64),
            "dkappa_ds": np.zeros(n_samples, dtype=np.float64),
            "arc_s": np.zeros(n_samples, dtype=np.float64),
            "arc_length": 0.0,
        }

    B0, B1, B2 = _cached_bspline_bases(ctrl.shape[0], n_samples, degree, closed)
    samples = B0 @ ctrl
    d1 = B1 @ ctrl
    d2 = B2 @ ctrl

    speed = np.hypot(d1[:, 0], d1[:, 1])
    safe_speed = np.maximum(speed, 1e-6)
    tangents = d1 / safe_speed[:, None]

    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    curvature = np.clip(cross / np.maximum(safe_speed ** 3, 1e-9), -1.0, 1.0)

    if closed:
        diffs = np.diff(np.vstack([samples, samples[:1]]), axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        arc_s = np.concatenate([[0.0], np.cumsum(ds[:-1])])
        arc_length = float(ds.sum())
        dk = np.roll(curvature, -1) - np.roll(curvature, 1)
        ds2 = np.maximum(ds + np.roll(ds, 1), 1e-4)
        dkappa_ds = np.clip(dk / ds2, -2.0, 2.0)
    else:
        diffs = np.diff(samples, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        arc_s = np.concatenate([[0.0], np.cumsum(ds)])
        arc_length = float(arc_s[-1])
        if arc_length > 1e-4:
            dkappa_ds = np.gradient(curvature, np.maximum(arc_s, np.linspace(0.0, 1e-4, n_samples)))
            dkappa_ds = np.clip(np.nan_to_num(dkappa_ds, nan=0.0, posinf=0.0, neginf=0.0), -2.0, 2.0)
        else:
            dkappa_ds = np.zeros(n_samples, dtype=np.float64)

    return {
        "samples": samples,
        "d1": d1,
        "d2": d2,
        "tangents": tangents,
        "curvature": curvature,
        "dkappa_ds": dkappa_ds,
        "arc_s": arc_s,
        "arc_length": arc_length,
    }


def resample_polyline(pts: np.ndarray, n_points: int, closed: bool = False) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.repeat(pts[:1], n_points, axis=0)
    work = np.vstack([pts, pts[:1]]) if closed else pts
    diffs = np.diff(work, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-6:
        return np.repeat(pts[:1], n_points, axis=0)
    s_new = np.linspace(0.0, total, n_points, endpoint=not closed)
    return np.stack([np.interp(s_new, s, work[:, 0]), np.interp(s_new, s, work[:, 1])], axis=-1)


def fit_polyakov_bspline(
    points: np.ndarray,
    n_ctrl: int = 8,
    weights: np.ndarray | None = None,
    lam_willmore: float = 0.08,
    lam_clothoid: float = 0.02,
    closed: bool = False,
) -> np.ndarray:
    """Fast cached Polyakov-Willmore-Clothoid regularized B-spline least squares."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.repeat(pts[:1], n_ctrl, axis=0)
    n_pts = max(24, n_ctrl * 3)
    if pts.shape[0] != n_pts:
        if weights is not None:
            w_orig = np.asarray(weights, dtype=np.float64)
            w = np.interp(np.linspace(0.0, 1.0, n_pts), np.linspace(0.0, 1.0, len(w_orig)), w_orig)
        else:
            w = np.ones(n_pts, dtype=np.float64)
        pts = resample_polyline(pts, n_pts, closed=closed)
    else:
        w = np.ones(n_pts, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    w = np.clip(w, 0.05, 10.0)
    if not closed:
        w = w.copy()
        w[0] *= 4.0
        w[-1] *= 4.0

    B = bspline_basis_matrix(n_ctrl, n_pts, degree=3, closed=closed)
    G2, G3 = _cached_diff_gram(n_ctrl, closed)
    BW = B * w[:, None]
    A = BW.T @ B + lam_willmore * G2 + lam_clothoid * G3 + 1e-6 * np.eye(n_ctrl)
    ctrl = np.linalg.solve(A, BW.T @ pts)
    if not closed:
        ctrl[0] = 0.85 * pts[0] + 0.15 * ctrl[0]
        ctrl[-1] = 0.85 * pts[-1] + 0.15 * ctrl[-1]
    return ctrl


def hermite_willmore_connector(
    p0: np.ndarray,
    t0: np.ndarray,
    p1: np.ndarray,
    t1: np.ndarray,
    n_ctrl: int = 8,
) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    t0 = np.asarray(t0, dtype=np.float64)
    t1 = np.asarray(t1, dtype=np.float64)
    t0 = t0 / max(np.linalg.norm(t0), 1e-6)
    t1 = t1 / max(np.linalg.norm(t1), 1e-6)

    chord = np.linalg.norm(p1 - p0)
    cos_ang = float(np.clip(np.dot(t0, t1), -1.0, 1.0))
    scale = (0.35 + 0.12 * (1.0 - cos_ang) * 0.5) * max(chord, 1.0)
    c1 = p0 + scale * t0
    c2 = p1 - scale * t1

    u = np.linspace(0.0, 1.0, 24)[:, None]
    bez = ((1 - u) ** 3) * p0 + 3 * ((1 - u) ** 2) * u * c1 + 3 * (1 - u) * (u ** 2) * c2 + (u ** 3) * p1
    return fit_polyakov_bspline(bez, n_ctrl=n_ctrl, lam_willmore=0.04, lam_clothoid=0.01, closed=False)
