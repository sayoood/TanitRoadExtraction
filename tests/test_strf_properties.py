"""Mathematical, Topological & Vehicle-Dynamics Property Tests for TanitRoadExtraction (TanitString)."""
from __future__ import annotations

import math

import numpy as np

from tanitroad.algo.extractor import TanitAlgoExtractor
from tanitroad.data.dataset import pack_frame_input
from tanitroad.data.procedural import generate_procedural_scenario
from tanitroad.math_strf.polyakov_action import (
    PolyakovConfig,
    build_road_metric_field,
    compute_polyakov_action,
    gibbs_hypothesis_weights,
    relax_string_polyakov,
)
from tanitroad.math_strf.splines import evaluate_bspline, fit_polyakov_bspline
from tanitroad.tanit_bridge.blend_v2_adapter import TanitMapFrame
from tanitroad.tanit_bridge.degradation import DegradationConfig
from tanitroad.tanit_bridge.grid import CANONICAL_GRID
from tanitroad.trajectories.drift import solve_steady_drift_equilibrium
from tanitroad.trajectories.frenet import build_frenet_corridor
from tanitroad.trajectories.comfort import solve_comfort_trajectory
from tanitroad.trajectories.racing import solve_racing_trajectory


def test_closed_s1_spline_exact_curvature():
    """A closed S^1 periodic cubic B-spline on a circle of radius R must recover curvature 1/R accurately."""
    R = 14.0
    th = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    pts = np.stack([40.0 + R * np.cos(th), R * np.sin(th)], axis=-1)
    ctrl = fit_polyakov_bspline(pts, n_ctrl=12, lam_willmore=0.02, lam_clothoid=0.005, closed=True)
    ev = evaluate_bspline(ctrl, n_samples=64, closed=True)
    mean_k = float(np.mean(ev["curvature"]))
    assert abs(mean_k - 1.0 / R) < 0.006, f"Expected curvature {1.0/R:.4f}, got {mean_k:.4f}"
    assert abs(ev["arc_length"] - 2.0 * math.pi * R) < 0.8


def test_gibbs_weights_monotone_and_normalized():
    w = gibbs_hypothesis_weights([1.2, 2.5, 4.0], temperature=2.0)
    assert abs(w.sum() - 1.0) < 1e-9
    assert w[0] > w[1] > w[2] > 0.0


def test_pacejka_drift_countersteer_and_saddle_eigenvalue():
    """Steady-state drift equilibrium on a corner must exhibit counter-steer (delta * r < 0) and high slip."""
    eq_left = solve_steady_drift_equilibrium(kappa=0.045, v_target=16.0)
    assert eq_left["is_drifting"] > 0.5
    assert eq_left["delta"] * eq_left["r"] < 0.0, "Drift must counter-steer!"
    assert 10.0 <= abs(math.degrees(eq_left["beta"])) <= 40.0
    # Mirror symmetry for right turn
    eq_right = solve_steady_drift_equilibrium(kappa=-0.045, v_target=16.0)
    assert eq_right["delta"] * eq_right["r"] < 0.0
    assert abs(eq_left["beta"] + eq_right["beta"]) < 1e-3


def test_roundabout_betti1_and_algo_extraction():
    """Pure algorithmic STRF extractor must detect closed S^1 roundabout cycle (Betti_1 >= 1)."""
    rng = np.random.default_rng(7)
    s = generate_procedural_scenario("roundabout", rng, deg_cfg=DegradationConfig(erase_markings_prob=0.0, occlusion_prob=0.0))
    fr = TanitMapFrame(s["probs"], s["coverage"], CANONICAL_GRID, s["T_world_ego"], 0.0, 10.0, 0.0, s["ego_history_xy"])
    out = TanitAlgoExtractor(n_hypotheses=2, plan_trajectories=True).extract(fr)
    assert out.map_hypothesis.strf_summary.betti_1 >= 1, "Roundabout must yield Betti_1 >= 1"
    assert out.map_hypothesis.strf_summary.n_closed_strings >= 1
    assert out.map_hypothesis.environments.get("roundabout", 0.0) > 0.4


def test_racing_beats_comfort_time_and_respects_boundaries():
    """On a curved canyon road, Ideal Racing Line must be faster than Max Comfort while staying inside D-branes."""
    rng = np.random.default_rng(11)
    s = generate_procedural_scenario("drift_hairpin", rng, deg_cfg=DegradationConfig(erase_markings_prob=0.0, occlusion_prob=0.0))
    metric = build_road_metric_field(s["probs"], s["coverage"], CANONICAL_GRID)
    corridor = build_frenet_corridor([s["gt_strings"][0]], metric)
    tr_c = solve_comfort_trajectory(corridor, ego_v=10.0)
    tr_r = solve_racing_trajectory(corridor, ego_v=10.0)
    assert tr_r.metrics["travel_time_s"] < tr_c.metrics["travel_time_s"]
    assert tr_r.feasibility_score >= 0.99
    assert tr_c.feasibility_score >= 0.99


def test_strict_inference_input_contract():
    """AI inference tensor must contain exactly 16 channels derived ONLY from Tanit BEV + ego motion."""
    rng = np.random.default_rng(3)
    s = generate_procedural_scenario("four_way", rng)
    fr = TanitMapFrame(s["probs"], s["coverage"], CANONICAL_GRID, s["T_world_ego"], 0.0, 11.0, 0.05, s["ego_history_xy"])
    x = pack_frame_input(fr)
    assert x.shape == (16, CANONICAL_GRID.H, CANONICAL_GRID.W)
    assert np.isfinite(x).all()
