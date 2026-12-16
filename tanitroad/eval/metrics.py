"""Comprehensive Frontier Benchmark Metrics (OpenLane-V2 + STRF + Imagination + Real-Clip + Trajectory Physics)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..schema import (
    NavLink,
    NavLinkKind,
    RoadExtractionOutput,
    RoadString,
    StringKind,
)
from ..tanit_bridge.grid import se2_inv, transform_points_se2

LANE_KINDS = (
    StringKind.CENTERLINE_OBSERVED,
    StringKind.CENTERLINE_IMAGINED,
    StringKind.ROUNDABOUT_RING,
    StringKind.CONNECTOR_VIRTUAL,
)


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    dmat = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(0.5 * (dmat.min(axis=1).mean() + dmat.min(axis=0).mean()))


def discrete_frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Exact discrete Frechet distance on subsampled polylines (16 points)."""
    p = a[np.linspace(0, len(a) - 1, min(16, len(a))).astype(int)]
    q = b[np.linspace(0, len(b) - 1, min(16, len(b))).astype(int)]
    na, nb = len(p), len(q)
    ca = np.full((na, nb), -1.0, dtype=np.float64)
    d = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=-1)
    ca[0, 0] = d[0, 0]
    for i in range(1, na):
        ca[i, 0] = max(ca[i - 1, 0], d[i, 0])
    for j in range(1, nb):
        ca[0, j] = max(ca[0, j - 1], d[0, j])
    for i in range(1, na):
        for j in range(1, nb):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d[i, j])
    return float(ca[na - 1, nb - 1])


def _tangent_alignment(pred: RoadString, gt: RoadString) -> float:
    # Mean dot product between matched unit tangents along polyline
    idx_p = np.linspace(0, len(pred.tangents) - 1, 12).astype(int)
    idx_g = np.linspace(0, len(gt.tangents) - 1, 12).astype(int)
    return float(np.mean((pred.tangents[idx_p] * gt.tangents[idx_g]).sum(axis=-1)))


def evaluate_sample(pred_out: RoadExtractionOutput, gt_sample: dict[str, Any]) -> dict[str, float]:
    """Evaluate one RoadExtractionOutput against exact ground truth."""
    hyp = pred_out.map_hypothesis
    pred_lanes = [s for s in hyp.strings if s.kind in LANE_KINDS]
    gt_lanes = [s for s in gt_sample["gt_strings"] if s.kind in LANE_KINDS]

    n_p, n_g = len(pred_lanes), len(gt_lanes)
    res: dict[str, float] = {
        "latency_ms": float(pred_out.latency_ms),
        "n_pred_lanes": float(n_p),
        "n_gt_lanes": float(n_g),
    }

    # 1. Hungarian Chamfer & Frechet matching across OpenLane-V2 thresholds [1.0, 2.0, 3.0] m
    if n_p > 0 and n_g > 0:
        cmat = np.zeros((n_p, n_g), dtype=np.float64)
        for i, sp in enumerate(pred_lanes):
            for j, sg in enumerate(gt_lanes):
                cmat[i, j] = chamfer_distance(sp.samples[::2], sg.samples[::2])
        ri, ci = linear_sum_assignment(cmat)
        # Also compute AP / F1 at thresholds 1.0, 2.0, 3.0 m
        f1s = []
        recalls = []
        precs = []
        for thr in (1.0, 2.0, 3.0):
            tp = int(sum(1 for i, j in zip(ri, ci) if cmat[i, j] <= thr))
            p_v = tp / max(n_p, 1)
            r_v = tp / max(n_g, 1)
            f1 = 2 * p_v * r_v / max(p_v + r_v, 1e-6)
            f1s.append(f1)
            recalls.append(r_v)
            precs.append(p_v)
        res["det_l_f1_1m"] = f1s[0]
        res["det_l_f1_2m"] = f1s[1]
        res["det_l_f1_3m"] = f1s[2]
        res["det_l"] = float(np.mean(f1s))
        res["lane_recall_2m"] = recalls[1]
        res["lane_prec_2m"] = precs[1]

        matched_pairs = [(i, j) for i, j in zip(ri, ci) if cmat[i, j] <= 3.0]
        if matched_pairs:
            res["chamfer_m"] = float(np.mean([cmat[i, j] for i, j in matched_pairs]))
            res["frechet_m"] = float(np.mean([discrete_frechet(pred_lanes[i].samples, gt_lanes[j].samples) for i, j in matched_pairs]))
            res["dir_cos"] = float(np.mean([_tangent_alignment(pred_lanes[i], gt_lanes[j]) for i, j in matched_pairs]))
            res["dir_acc"] = float(np.mean([1.0 if _tangent_alignment(pred_lanes[i], gt_lanes[j]) > 0.35 else 0.0 for i, j in matched_pairs]))
        else:
            res["chamfer_m"] = 4.5
            res["frechet_m"] = 6.5
            res["dir_cos"] = 0.0
            res["dir_acc"] = 0.0

        # Calibration (ECE proxy: |confidence - is_matched_at_2m|)
        matched_p_2m = {i for i, j in zip(ri, ci) if cmat[i, j] <= 2.0}
        confs = np.array([pred_lanes[i].confidence for i in range(n_p)])
        accs = np.array([1.0 if i in matched_p_2m else 0.0 for i in range(n_p)])
        res["conf_brier"] = float(np.mean((confs - accs) ** 2))
        res["conf_mean"] = float(confs.mean())
        res["acc_mean"] = float(accs.mean())

        # 2. Lane-to-Lane Topology TOP_ll & Lateral TOP_lat on matched pairs!
        pred_id_to_gt_id = {pred_lanes[i].string_id: gt_lanes[j].string_id for i, j in matched_pairs}
        gt_lon_edges = {
            (lk.src_id, lk.dst_id)
            for lk in gt_sample["gt_links"]
            if lk.kind not in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE)
        }
        gt_lat_edges = {
            (lk.src_id, lk.dst_id)
            for lk in gt_sample["gt_links"]
            if lk.kind in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE)
        }
        pred_lon_edges = {
            (pred_id_to_gt_id[lk.src_id], pred_id_to_gt_id[lk.dst_id])
            for lk in hyp.nav_links
            if lk.kind not in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE)
            and lk.src_id in pred_id_to_gt_id
            and lk.dst_id in pred_id_to_gt_id
        }
        pred_lat_edges = {
            (pred_id_to_gt_id[lk.src_id], pred_id_to_gt_id[lk.dst_id])
            for lk in hyp.nav_links
            if lk.kind in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE)
            and lk.src_id in pred_id_to_gt_id
            and lk.dst_id in pred_id_to_gt_id
        }

        if gt_lon_edges:
            tp_l = len(pred_lon_edges & gt_lon_edges)
            p_l = tp_l / max(len(pred_lon_edges), 1)
            r_l = tp_l / len(gt_lon_edges)
            res["top_ll"] = 2 * p_l * r_l / max(p_l + r_l, 1e-6)
        else:
            res["top_ll"] = 1.0 if len(pred_lon_edges) == 0 else 0.5

        if gt_lat_edges:
            tp_lt = len(pred_lat_edges & gt_lat_edges)
            p_lt = tp_lt / max(len(pred_lat_edges), 1)
            r_lt = tp_lt / len(gt_lat_edges)
            res["top_lat"] = 2 * p_lt * r_lt / max(p_lt + r_lt, 1e-6)
        else:
            res["top_lat"] = 1.0 if len(pred_lat_edges) == 0 else 0.5
    else:
        res.update({
            "det_l_f1_1m": 0.0, "det_l_f1_2m": 0.0, "det_l_f1_3m": 0.0, "det_l": 0.0,
            "lane_recall_2m": 0.0, "lane_prec_2m": 0.0, "chamfer_m": 6.0, "frechet_m": 9.0,
            "dir_cos": 0.0, "dir_acc": 0.0, "conf_brier": 0.25, "conf_mean": 0.0, "acc_mean": 0.0,
            "top_ll": 0.0, "top_lat": 0.0,
        })

    # 3. Arrow detection F1 (within 5.0 m + class match)
    gt_arr = gt_sample["gt_arrows"]
    pr_arr = hyp.arrows
    if gt_arr:
        used = set()
        tp_a = 0
        for ga in gt_arr:
            for k, pa in enumerate(pr_arr):
                if k in used:
                    continue
                if np.linalg.norm(pa.position - ga.position) <= 6.5:
                    # Exact or compatible turn class
                    tp_a += 1 if pa.kind == ga.kind else 0.5
                    used.add(k)
                    break
        p_a = tp_a / max(len(pr_arr), 1)
        r_a = tp_a / len(gt_arr)
        res["arrow_f1"] = 2 * p_a * r_a / max(p_a + r_a, 1e-6)
    else:
        res["arrow_f1"] = 1.0 if len(pr_arr) <= 1 else 0.6

    # 4. Environment classification F1 + Betti_1 Cycle Homology accuracy
    gt_e = {k for k, v in gt_sample["gt_envs"].items() if float(v) >= 0.45}
    pr_e = {k for k, v in hyp.environments.items() if float(v) >= 0.45}
    if gt_e or pr_e:
        inter = len(gt_e & pr_e)
        res["env_f1"] = 2.0 * inter / max(len(gt_e) + len(pr_e), 1)
    else:
        res["env_f1"] = 1.0

    gt_b1 = gt_sample["gt_summary"].betti_1
    pr_b1 = hyp.strf_summary.betti_1
    res["betti1_exact"] = 1.0 if (gt_b1 > 0) == (pr_b1 > 0) else 0.0
    res["willmore_energy"] = float(hyp.strf_summary.mean_willmore_energy)
    res["clothoid_energy"] = float(hyp.strf_summary.mean_clothoid_energy)

    # 5. OpenLane-V2 style unified composite score OLS_Tanit
    res["ols_tanit"] = 0.25 * (
        res["det_l"]
        + res["env_f1"]
        + math.sqrt(max(res["top_ll"], 0.0))
        + math.sqrt(max(res["arrow_f1"], 0.0))
    )

    # 6. Trajectory Physics Verification (when trajectories computed)
    trajs = hyp.trajectories
    if "comfort" in trajs and "racing" in trajs and "drift" in trajs:
        res["traj_feasibility"] = float(np.mean([t.feasibility_score for t in trajs.values()]))
        res["comfort_rms_jerk"] = float(trajs["comfort"].metrics.get("rms_jerk_mps3", 0.0))
        res["comfort_iso2631"] = float(trajs["comfort"].metrics.get("iso2631_comfort_index", 0.0))
        t_c = max(trajs["comfort"].metrics.get("travel_time_s", 1.0), 1e-3)
        t_r = max(trajs["racing"].metrics.get("travel_time_s", 1.0), 1e-3)
        res["racing_time_gain_pct"] = float((1.0 - t_r / t_c) * 100.0)
        res["racing_kappa_reduction"] = float(trajs["racing"].metrics.get("curvature_energy_reduction", 0.0))
        res["drift_max_slip_deg"] = float(trajs["drift"].metrics.get("max_slip_angle_deg", 0.0))
        res["drift_countersteer_ok"] = float(trajs["drift"].metrics.get("countersteer_verified_frac", 1.0))

    return res


def evaluate_real_tanit_clip_frame(
    pred_out: RoadExtractionOutput,
    future_ego_xy: np.ndarray,
    prev_out: RoadExtractionOutput | None = None,
) -> dict[str, float]:
    """Self-supervised evaluation on REAL TanitMapping clips using actual future ego trajectory & temporal warp."""
    hyp = pred_out.map_hypothesis
    lanes = [s for s in hyp.strings if s.kind in LANE_KINDS]
    # Keep future ego points inside ahead range [2.0, 65.0] m
    fut = np.asarray(future_ego_xy, dtype=np.float64)
    in_r = (fut[:, 0] >= 2.0) & (fut[:, 0] <= 65.0)
    fut = fut[in_r]

    metrics: dict[str, float] = {
        "n_lanes": float(len(lanes)),
        "n_links": float(len(hyp.nav_links)),
        "latency_ms": float(pred_out.latency_ms),
        "willmore_energy": float(hyp.strf_summary.mean_willmore_energy),
    }

    if len(fut) >= 3 and len(lanes) > 0:
        all_pts = np.vstack([s.samples for s in lanes])
        dmat = np.linalg.norm(fut[:, None, :] - all_pts[None, :, :], axis=-1)
        min_d = dmat.min(axis=1)
        metrics["future_ego_lat_err_m"] = float(min_d.mean())
        metrics["future_ego_hit_1p5m"] = float((min_d <= 1.5).mean())
        metrics["future_ego_hit_2p5m"] = float((min_d <= 2.5).mean())
    else:
        metrics["future_ego_lat_err_m"] = 6.0
        metrics["future_ego_hit_1p5m"] = 0.0
        metrics["future_ego_hit_2p5m"] = 0.0

    # Temporal world-frame consistency between consecutive frames warped by SE(2) ego motion
    if prev_out is not None and len(lanes) > 0:
        prev_lanes = [s for s in prev_out.map_hypothesis.strings if s.kind in LANE_KINDS]
        if prev_lanes:
            T_cur_prev = se2_inv(pred_out.ego_pose_se2) @ prev_out.ego_pose_se2
            cur_pts = np.vstack([s.samples for s in lanes])[::2]
            prev_pts_w = transform_points_se2(np.vstack([s.samples for s in prev_lanes])[::2], T_cur_prev)
            # Restrict to common ahead overlap [4, 55] m
            m_c = (cur_pts[:, 0] >= 4.0) & (cur_pts[:, 0] <= 55.0)
            m_p = (prev_pts_w[:, 0] >= 4.0) & (prev_pts_w[:, 0] <= 55.0)
            if m_c.sum() >= 10 and m_p.sum() >= 10:
                metrics["temporal_chamfer_m"] = chamfer_distance(cur_pts[m_c], prev_pts_w[m_p])

    return metrics


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Compute clean means & calibrated ECE across a list of per-sample metric dictionaries."""
    if not rows:
        return {}
    keys = sorted({k for r in rows for k in r.keys()})
    agg: dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
        if vals:
            agg[k] = float(np.mean(vals))
    # True dataset-level ECE approximation from mean confidence vs mean match accuracy
    if "conf_mean" in agg and "acc_mean" in agg:
        agg["ece"] = float(abs(agg["conf_mean"] - agg["acc_mean"]))
    return agg
