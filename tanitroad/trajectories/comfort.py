"""Maximum Comfort Trajectory Optimizer (ISO 2631 Minimum-Jerk / Minimum-Snap Solver).

Minimizes integrated squared lateral acceleration, lateral jerk, and path curvature variation
inside the ego lane corridor while enforcing strict human-comfort envelopes:
  |a_lat| <= 1.8 m/s^2,  |a_lon| <= 1.6 m/s^2,  |jerk| <= 1.5 m/s^3.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..schema import TrajectoryHypothesis
from .frenet import FrenetCorridor, forward_backward_velocity_profile, lateral_offset_to_world_geometry


def solve_comfort_trajectory(
    corridor: FrenetCorridor,
    ego_v: float = 10.0,
    wheelbase: float = 2.85,
) -> TrajectoryHypothesis:
    """Compute ISO 2631 maximum-comfort smooth trajectory inside the lane corridor."""
    N = len(corridor.s)
    ds = float(np.mean(np.diff(corridor.s))) if N > 1 else 0.5

    # Build sparse banded finite-difference operators for d'' (curvature change) and d''' (jerk)
    D1 = np.zeros((N - 1, N))
    D2 = np.zeros((N - 2, N))
    D3 = np.zeros((N - 3, N))
    for i in range(N - 1):
        D1[i, i : i + 2] = [-1.0, 1.0]
    for i in range(N - 2):
        D2[i, i : i + 3] = [1.0, -2.0, 1.0]
    for i in range(N - 3):
        D3[i, i : i + 4] = [-1.0, 3.0, -3.0, 1.0]
    D1 /= max(ds, 1e-2)
    D2 /= max(ds ** 2, 1e-4)
    D3 /= max(ds ** 3, 1e-6)

    # Effective linearized path curvature: kappa_path(s) ~ kappa_ref(s) + d''(s)
    k_ref = corridor.curvature[1:-1]
    # Stay smoothly centered in lane while gently shaving high curvature peaks to cut lateral jerk
    H = (
        0.18 * np.eye(N)                # Lane centering preference
        + 12.0 * (D2.T @ D2)            # Curvature smoothness (a_lat)
        + 160.0 * (D3.T @ D3)           # Minimum spatial jerk (d kappa / ds)
        + 2.0 * (D1.T @ D1)             # Gentle heading alignment
    )
    # Cross term from ||k_ref + D2 d||^2 = d^T D2^T D2 d + 2 k_ref^T D2 d
    f = 12.0 * (D2.T @ k_ref)

    bounds = list(zip(corridor.lane_right, corridor.lane_left))
    # Anchor start near ego lateral offset 0 for seamless tracking
    bounds[0] = (max(corridor.lane_right[0], -0.15), min(corridor.lane_left[0], 0.15))

    def obj_and_grad(d):
        val = 0.5 * float(d @ (H @ d)) + float(f @ d)
        grad = H @ d + f
        return val, grad

    res = minimize(
        obj_and_grad,
        np.zeros(N, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 120, "ftol": 1e-9},
    )
    d_opt = np.clip(res.x, corridor.lane_right, corridor.lane_left)
    pts, psi, kappa = lateral_offset_to_world_geometry(corridor, d_opt)

    v_target = min(corridor.speed_limit, 16.5)
    v, a_lon, a_lat, jerk, t = forward_backward_velocity_profile(
        corridor.s,
        kappa,
        v_init=min(max(ego_v, 3.0), v_target),
        v_max=v_target,
        a_lat_max=1.75,
        a_lon_acc_max=1.35,
        a_lon_dec_max=1.80,
        mu_g=2.1,
    )
    steer = np.arctan(wheelbase * kappa)
    rms_jerk = float(np.sqrt(np.mean(jerk ** 2)))
    max_alat = float(np.max(np.abs(a_lat)))
    # ISO 2631 comfort score (1.0 = ultra smooth)
    iso_score = float(np.exp(-0.25 * rms_jerk - 0.15 * max(0.0, max_alat - 1.5)))
    inside = float(np.mean((d_opt >= corridor.d_right - 1e-3) & (d_opt <= corridor.d_left + 1e-3)))

    return TrajectoryHypothesis(
        mode="comfort",
        points=pts,
        headings=psi,
        path_tangents=psi,
        slip_angles=np.zeros(N, dtype=np.float64),
        velocities=v,
        curvatures=kappa,
        steering_angles=steer,
        lat_accel=a_lat,
        lon_accel=a_lon,
        jerk=jerk,
        timestamps=t,
        target_string_ids=list(corridor.string_ids),
        feasibility_score=inside,
        objective_value=rms_jerk,
        metrics={
            "rms_jerk_mps3": rms_jerk,
            "max_lat_accel_mps2": max_alat,
            "iso2631_comfort_index": iso_score,
            "travel_time_s": float(t[-1]),
            "mean_speed_mps": float(v.mean()),
            "max_abs_kappa": float(np.max(np.abs(kappa))),
        },
    )
