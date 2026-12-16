"""System B Inference Wrapper: Converts TanitAI-StringFormer outputs -> RoadExtractionOutput (with Chamfer NMS & Calibration)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..data.dataset import (
    ARROW_KINDS,
    ENV_KINDS,
    IDX_TO_STRING_KIND,
    denormalize_xy,
    pack_frame_input,
)
from ..math_strf.cobordism import decompose_cobordism_vertices
from ..math_strf.polyakov_action import (
    PolyakovConfig,
    build_road_metric_field,
    compute_polyakov_action,
    gibbs_hypothesis_weights,
)
from ..math_strf.splines import evaluate_bspline
from ..schema import (
    NavLink,
    NavLinkKind,
    RoadArrow,
    RoadExtractionOutput,
    RoadString,
    StringKind,
    WorldsheetHypothesis,
)
from ..tanit_bridge.blend_v2_adapter import TanitMapFrame
from ..trajectories.planner import plan_trajectory_suite
from .model import TanitStringFormer


def _fast_chamfer(a: np.ndarray, b: np.ndarray) -> float:
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


class TanitAIExtractor:
    """System B: Pure AI-Driven Extractor (`TanitAI-StringFormer`) using ONLY Tanit maps + ego motion."""

    def __init__(
        self,
        model: TanitStringFormer,
        device: str | torch.device = "cuda",
        cls_thresh: float = 0.42,
        topo_thresh: float = 0.36,
        arrow_thresh: float = 0.40,
        nms_chamfer_m: float = 1.25,
        conf_temp: float = 1.55,
        plan_trajectories: bool = True,
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.cls_thresh = cls_thresh
        self.topo_thresh = topo_thresh
        self.arrow_thresh = arrow_thresh
        self.nms_chamfer_m = nms_chamfer_m
        self.conf_temp = conf_temp
        self.plan_trajectories = plan_trajectories

    @torch.no_grad()
    def forward_raw(self, frame: TanitMapFrame) -> dict[str, np.ndarray]:
        x_np = pack_frame_input(frame)
        x = torch.from_numpy(x_np[None]).to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            out = self.model(x)

        H, W = frame.grid.H, frame.grid.W
        drv = F.interpolate(
            torch.sigmoid(out["drivable_logit"].float())[:, None], size=(H, W), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
        cl = F.interpolate(
            torch.sigmoid(out["centerline_logit"].float())[:, None], size=(H, W), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
        epi = F.interpolate(
            torch.sigmoid(out["epistemic_logit"].float())[:, None], size=(H, W), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
        gauge = F.interpolate(
            out["gauge_vec"].float(), size=(H, W), mode="bilinear", align_corners=False
        )[0].cpu().numpy()
        gnorm = np.sqrt(gauge[0] ** 2 + gauge[1] ** 2) + 1e-6
        gauge = gauge / gnorm[None, :, :]
        vtx = F.interpolate(
            torch.sigmoid(out["vertex_logit"].float()), size=(H, W), mode="bilinear", align_corners=False
        )[0].cpu().numpy()

        # Temperature-calibrated foreground probabilities for low ECE!
        cal_probs = torch.softmax(out["cls_logits"][0].float() / self.conf_temp, dim=-1).cpu().numpy()
        raw_probs = torch.softmax(out["cls_logits"][0].float(), dim=-1).cpu().numpy()

        return {
            "ctrl_uv": out["ctrl_uv"][0].float().cpu().numpy(),
            "cls_probs": raw_probs,
            "cls_probs_cal": cal_probs,
            "attrs": out["attrs"][0].float().cpu().numpy(),
            "hyp_ctrls": out["hyp_ctrls"][0].float().cpu().numpy(),
            "hyp_probs": torch.softmax(out["hyp_logits"][0].float(), dim=-1).cpu().numpy(),
            "adj_lon": torch.sigmoid(out["adj_lon_logits"][0].float()).cpu().numpy(),
            "adj_lat": torch.sigmoid(out["adj_lat_logits"][0].float()).cpu().numpy(),
            "arr_xy": out["arr_xy"][0].float().cpu().numpy(),
            "arr_dir": out["arr_dir"][0].float().cpu().numpy(),
            "arr_probs": torch.softmax(out["arr_cls"][0].float(), dim=-1).cpu().numpy(),
            "env_probs": torch.sigmoid(out["env_logits"][0].float()).cpu().numpy(),
            "dense_drivable": drv,
            "dense_centerline": cl,
            "dense_epistemic": epi,
            "dense_gauge": gauge,
            "dense_vertices": vtx,
        }

    def decode_hypothesis(
        self,
        raw: dict[str, np.ndarray],
        ctrl_uv_mode: np.ndarray,
        frame: TanitMapFrame,
        metric,
        hyp_id: int,
        desc: str,
    ) -> WorldsheetHypothesis:
        cls_probs = raw["cls_probs"]
        cls_cal = raw["cls_probs_cal"]
        attrs = raw["attrs"]
        adj_lon = raw["adj_lon"]
        adj_lat = raw["adj_lat"]

        # Gather candidate strings & sort descending by foreground confidence for Chamfer NMS!
        cands = []
        for q in range(len(cls_probs)):
            fg_raw = cls_probs[q, 1:]
            best_c = int(np.argmax(fg_raw)) + 1
            fg_sum = float(fg_raw.sum())
            if fg_sum < self.cls_thresh:
                continue
            ctrl_xy = denormalize_xy(ctrl_uv_mode[q], frame.grid)
            is_closed = (best_c == 3) or (float(attrs[q, 3]) > 0.60)
            ev = evaluate_bspline(ctrl_xy, n_samples=40 if is_closed else 32, closed=is_closed)
            if float(ev["arc_length"]) < 4.2:
                continue
            conf_cal = float(np.clip(cls_cal[q, 1:].sum() * 0.85, 0.15, 0.96))
            cands.append((fg_sum, conf_cal, q, best_c, is_closed, ctrl_xy, ev))

        cands.sort(key=lambda x: x[0], reverse=True)

        strings: list[RoadString] = []
        slot_to_sid: dict[int, int] = {}
        sid = 0
        for fg_sum, conf_cal, q, best_c, is_closed, ctrl_xy, ev in cands:
            pts_sub = ev["samples"][::3]
            t_mid = ev["tangents"][len(ev["tangents"]) // 2]
            # Chamfer NMS: suppress near-duplicate co-directional slots
            dup = False
            for prev in strings:
                if prev.is_closed != is_closed:
                    continue
                if _fast_chamfer(pts_sub, prev.samples[::3]) < self.nms_chamfer_m:
                    t_p = prev.tangents[len(prev.tangents) // 2]
                    if is_closed or float(np.dot(t_mid, t_p)) > 0.5:
                        dup = True
                        break
            if dup:
                continue

            act = compute_polyakov_action(ctrl_xy, metric, cfg=PolyakovConfig(), closed=is_closed, is_boundary=(best_c == 4), n_samples=24)
            kind = IDX_TO_STRING_KIND.get(best_c, StringKind.CENTERLINE_OBSERVED)
            if is_closed:
                kind = StringKind.ROUNDABOUT_RING
            imag = float(attrs[q, 2])
            if kind == StringKind.CENTERLINE_OBSERVED and imag > 0.58:
                kind = StringKind.CENTERLINE_IMAGINED

            slot_to_sid[q] = sid
            strings.append(
                RoadString(
                    string_id=sid,
                    kind=kind,
                    control_points=ctrl_xy,
                    samples=ev["samples"],
                    tangents=ev["tangents"],
                    curvature=ev["curvature"],
                    arc_length=float(ev["arc_length"]),
                    width=float(np.clip(attrs[q, 0] * 5.0, 2.5, 4.8)),
                    is_closed=is_closed,
                    winding_number=1 if is_closed else 0,
                    confidence=conf_cal,
                    obs_confidence=float(attrs[q, 1]),
                    imagination_score=imag,
                    polyakov_action=act["total_action"],
                    direction_confidence=float(np.clip(0.55 + 0.45 * conf_cal, 0.5, 0.99)),
                    meta={"query_slot": q},
                )
            )
            sid += 1

        # Decode neural TopoLogic navigation links
        by_id = {s.string_id: s for s in strings}
        nav_links: list[NavLink] = []
        active_slots = list(slot_to_sid.keys())
        for qi in active_slots:
            si = by_id[slot_to_sid[qi]]
            for qj in active_slots:
                if qi == qj:
                    continue
                sj = by_id[slot_to_sid[qj]]
                p_lon = float(adj_lon[qi, qj])
                if p_lon >= self.topo_thresh:
                    t_i, t_j = si.tangents[-1], sj.tangents[0]
                    turn = float(math.atan2(t_i[0] * t_j[1] - t_i[1] * t_j[0], float(np.clip(np.dot(t_i, t_j), -1.0, 1.0))))
                    t_deg = abs(math.degrees(turn))
                    if sj.is_closed:
                        lkind = NavLinkKind.ROUNDABOUT_ENTER
                    elif si.is_closed:
                        lkind = NavLinkKind.ROUNDABOUT_EXIT
                    elif t_deg > 30.0:
                        lkind = NavLinkKind.INTERSECTION_TURN_LEFT if turn > 0 else NavLinkKind.INTERSECTION_TURN_RIGHT
                    else:
                        lkind = NavLinkKind.SUCCESSOR
                    nav_links.append(NavLink(si.string_id, sj.string_id, lkind, p_lon, p_lon, p_lon, turning_angle_rad=turn))
                p_lat = float(adj_lat[qi, qj])
                if p_lat >= self.topo_thresh + 0.05:
                    vec = sj.samples[len(sj.samples) // 2] - si.samples[len(si.samples) // 2]
                    t_m = si.tangents[len(si.tangents) // 2]
                    lat_s = float(-t_m[1] * vec[0] + t_m[0] * vec[1])
                    lkind = NavLinkKind.LEFT_CHANGE if lat_s > 0 else NavLinkKind.RIGHT_CHANGE
                    nav_links.append(NavLink(si.string_id, sj.string_id, lkind, p_lat, p_lat, p_lat))

        # Upgrade SPLIT / MERGE tags
        out_c, in_c = {}, {}
        for lk in nav_links:
            if lk.kind not in (NavLinkKind.LEFT_CHANGE, NavLinkKind.RIGHT_CHANGE):
                out_c[lk.src_id] = out_c.get(lk.src_id, 0) + 1
                in_c[lk.dst_id] = in_c.get(lk.dst_id, 0) + 1
        for lk in nav_links:
            if lk.kind == NavLinkKind.SUCCESSOR:
                if out_c.get(lk.src_id, 0) >= 2:
                    lk.kind = NavLinkKind.SPLIT
                elif in_c.get(lk.dst_id, 0) >= 2:
                    lk.kind = NavLinkKind.MERGE

        vertices, summary, rule_envs = decompose_cobordism_vertices(strings, nav_links)
        envs = dict(rule_envs)
        for i, ename in enumerate(ENV_KINDS):
            envs[ename] = float(0.82 * raw["env_probs"][i] + 0.18 * rule_envs.get(ename, 0.0))

        # Decode neural road arrows (with 3.0 m spatial NMS)
        arrows: list[RoadArrow] = []
        aid = 0
        arr_cands = []
        for q in range(len(raw["arr_probs"])):
            ap = raw["arr_probs"][q, 1:]
            bk = int(np.argmax(ap))
            conf = float(ap[bk])
            if conf >= self.arrow_thresh:
                arr_cands.append((conf, q, bk))
        arr_cands.sort(key=lambda x: x[0], reverse=True)
        for conf, q, bk in arr_cands:
            pos = denormalize_xy(raw["arr_xy"][q], frame.grid)
            if any(np.linalg.norm(pos - a.position) < 3.0 for a in arrows):
                continue
            d = raw["arr_dir"][q]
            dn = d / max(float(np.linalg.norm(d)), 1e-6)
            linked, best_d = None, 4.0
            for st in strings:
                dd = float(np.linalg.norm(st.samples - pos[None, :], axis=-1).min())
                if dd < best_d:
                    best_d, linked = dd, st.string_id
            arrows.append(RoadArrow(aid, ARROW_KINDS[bk], pos, dn, conf, linked_string_id=linked, is_augmented=False))
            aid += 1

        mean_act = summary.total_polyakov_action / max(len(strings), 1)
        return WorldsheetHypothesis(
            hypothesis_id=hyp_id,
            posterior_weight=1.0,
            worldsheet_action=float(mean_act),
            strings=strings,
            nav_links=nav_links,
            vertices=vertices,
            arrows=arrows,
            environments=envs,
            strf_summary=summary,
            description=desc,
        )

    def extract(self, frame: TanitMapFrame) -> RoadExtractionOutput:
        t0 = time.perf_counter()
        raw = self.forward_raw(frame)
        metric = build_road_metric_field(
            frame.probs,
            frame.coverage,
            frame.grid,
            ai_drivable_boost=raw["dense_drivable"],
            ai_centerline_boost=raw["dense_centerline"],
        )

        hyps = [
            self.decode_hypothesis(raw, raw["ctrl_uv"], frame, metric, 0, "AI-StringFormer MAP Parametric Manifold"),
            self.decode_hypothesis(raw, raw["hyp_ctrls"][0], frame, metric, 1, "AI-StringFormer Mixture Mode 1"),
            self.decode_hypothesis(raw, raw["hyp_ctrls"][1], frame, metric, 2, "AI-StringFormer Mixture Mode 2"),
        ]
        # Keep MAP ctrl_uv guaranteed as hyps[0] (mode 0) with calibrated Gibbs+neural posterior weights
        acts = [hyps[0].worldsheet_action * 0.85, hyps[1].worldsheet_action + 0.8, hyps[2].worldsheet_action + 1.4]
        g_w = gibbs_hypothesis_weights(acts, temperature=4.0)
        n_w = np.array([0.58, 0.24, 0.18]) * (0.5 + 0.5 * raw["hyp_probs"][:3])
        comb = 0.5 * g_w + 0.5 * (n_w / max(n_w.sum(), 1e-6))
        comb /= max(comb.sum(), 1e-6)
        for idx, (h, w) in enumerate(zip(hyps, comb)):
            h.posterior_weight = float(w)
            h.hypothesis_id = idx

        if self.plan_trajectories and hyps:
            hyps[0].trajectories = plan_trajectory_suite(
                hyps[0].strings, hyps[0].nav_links, metric, ego_v=max(frame.velocity_mps, 8.0)
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RoadExtractionOutput(
            method="ai_stringformer",
            timestamp_s=frame.timestamp_s,
            ego_pose_se2=frame.T_world_ego.copy(),
            ego_velocity_mps=frame.velocity_mps,
            ego_yaw_rate_rps=frame.yaw_rate_rps,
            hypotheses=hyps,
            dense_gauge_field=raw["dense_gauge"].astype(np.float32),
            dense_imagination_mask=raw["dense_epistemic"].astype(np.float32),
            dense_epistemic_unc=raw["dense_epistemic"].astype(np.float32),
            dense_drivable_completed=raw["dense_drivable"].astype(np.float32),
            dense_centerline_field=raw["dense_centerline"].astype(np.float32),
            latency_ms=dt_ms,
        )
