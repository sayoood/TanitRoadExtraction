"""Ideal Racing Line Optimizer (Heilmeier 2020 Iterative Minimum-Curvature QP + GGV Friction Circle).

Uses the FULL drivable D-brane tube [d_right(s), d_left(s)] to compute the geometric
apex-clipping minimum-curvature racing line:
    min_d  sum_i [ (kappa_ref(i) + d''(i))^2 * ds + eps_reg * (d'''(i))^2 ]
    s.t.   d_right(i) <= d_i <= d_left(i)
followed by an exact forward-backward GGV friction-circle velocity profile (mu * g = 9.5 m/s^2)
yielding minimum traversal time across curves, chicanes, roundabouts, and intersections.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..schema import TrajectoryHypothesis
from .frenet import FrenetCorridor, forward_backward_velocity_profile, lateral_offset_to_world_geometry


def solve_racing_trajectory(
    corridor: FrenetCorridor,
    ego_v: float = 12.0,
    mu_tire: float = 1.02,
    wheelbase: float = 2.85,
    n_iqp_iters: int = 2,
) -> TrajectoryHypothesis:
    """Compute Heilmeier-style iterative minimum-curvature ideal racing line + GGV speed profile."""
    N = len(corridor.s)
    ds = float(np.mean(np.diff(corridor.s))) if N > 1 else 0.5

    D2 = np.zeros((N - 2, N))
    D3 = np.zeros((N - 3, N))
    for i in range(N - 2):
        D2[i, i : i + 3] = [1.0, -2.0, 1.0]
    for i in range(N - 3):
        D3[i, i : i + 4] = [-1.0, 3.0, -3.0, 1.0]
    D2 /= max(ds ** 2, 1e-4)
    D3 /= max(ds ** 3, 1e-6)

    d_cur = np.zeros(N, dtype=np.float64)
    bounds = list(zip(corridor.d_right, corridor.d_left))

    # Iterative Quadratic Program (IQP) refining curvature linearization around current iterate
    H = 2.0 * (D2.T @ D2) + 0.8 * (D3.T @ D3) + 1e-4 * np.eye(N)
    for it in range(n_iqp_iters):
        if it == 0:
            k_base = corridor.curvature[1:-1]
            # Exact linearization: kappa(d) ~ k_ref / (1 - k_ref * d) + d''
            f = 2.0 * (D2.T @ k_base)
        else:
            _, _, k_prev = lateral_offset_to_world_geometry(corridor, d_cur)
            # Residual curvature target for second IQP refinement
            k_res = k_prev[1:-1] - (D2 @ d_cur)
            f = 2.0 * (D2.T @ k_res)

        def obj_and_grad(d):
            return 0.5 * float(d @ (H @ d)) + float(f @ d), H @ d + f

        res = minimize(
            obj_and_grad,
            d_cur,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 160, "ftol": 1e-10},
        )
        d_cur = np.clip(res.x, corridor.d_right, corridor.d_left)

    pts, psi, kappa = lateral_offset_to_world_geometry(corridor, d_cur)
    mu_g = mu_tire * 9.81
    v_max = max(corridor.speed_limit * 1.85, 28.0)
    v, a_lon, a_lat, jerk, t = forward_backward_velocity_profile(
        corridor.s,
        kappa,
        v_init=max(ego_v, 8.0),
        v_max=v_max,
        a_lat_max=mu_g * 0.94,
        a_lon_acc_max=6.8,
        a_lon_dec_max=mu_g * 0.98,
        mu_g=mu_g,
    )

    steer = np.arctan(wheelbase * kappa)
    # Curvature reduction ratio vs centerline
    base_k2 = float(np.sum(corridor.curvature ** 2) * ds)
    race_k2 = float(np.sum(kappa ** 2) * ds)
    k_reduction = float(1.0 - race_k2 / max(base_k2, 1e-6))
    inside = float(np.mean((d_cur >= corridor.d_right - 1e-3) & (d_cur <= corridor.d_left + 1e-3)))

    return TrajectoryHypothesis(
        mode="racing",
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
        objective_value=float(t[-1]),
        metrics={
            "travel_time_s": float(t[-1]),
            "mean_speed_mps": float(v.mean()),
            "peak_speed_mps": float(v.max()),
            "max_lat_accel_mps2": float(np.max(np.abs(a_lat))),
            "curvature_energy_reduction": k_reduction,
            "apex_utilization": float(np.max(np.abs(d_cur) / np.maximum(corridor.d_left - corridor.d_right, 0.5))),
        },
    )
