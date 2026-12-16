"""Comprehensive Benchmark & Ablation Runner on Google Colab GPU.

Evaluates:
  - Baseline 0: Simple Skeleton Baseline (no Polyakov, no Chan-Paton unmarked quantization)
  - System A: TanitAlgo-STRF (full pure mathematical/algorithmic STRF engine)
  - System B: TanitAI-StringFormer (full trained AI model) + 4 controlled ablations
  - System C: TanitHybrid-STRF (unified synergistic AI + Algorithmic STRF system)

Across 4 distinct benchmarks:
  1. Unseen Cross-City Real NAVSIM/nuPlan (`Pittsburgh Hazelwood`)
  2. Unmarked & Heavily-Occluded Imagination Stress Suite
  3. Complex Topology Suite (Roundabouts S^1, 4-Way/T Intersections, Highway Splits/Merges, Drift Hairpins)
  4. REAL TanitMapping Deployment Clips (`Sayood/tanitad-sam3-gt-v3` held-out clips with real ego motion!)
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/content/tanit_roadext/repo")

from tanitroad.ai.inference import TanitAIExtractor
from tanitroad.ai.model import StringFormerConfig, TanitStringFormer
from tanitroad.algo.extractor import TanitAlgoExtractor
from tanitroad.eval.metrics import aggregate_metrics, evaluate_real_tanit_clip_frame, evaluate_sample
from tanitroad.hybrid.extractor import TanitHybridExtractor
from tanitroad.math_strf.polyakov_action import PolyakovConfig
from tanitroad.tanit_bridge.blend_v2_adapter import TanitMapFrame
from tanitroad.tanit_bridge.grid import CANONICAL_GRID

WORK = Path("/content/tanit_roadext")
DATA_DIR = WORK / "data" / "packed_dataset"
RUNS_DIR = WORK / "runs"
OUT_DIR = WORK / "evidence"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sample_to_frame(s: dict) -> TanitMapFrame:
    return TanitMapFrame(
        probs=s["probs"],
        coverage=s["coverage"],
        grid=CANONICAL_GRID,
        T_world_ego=s["T_world_ego"],
        timestamp_s=0.0,
        velocity_mps=float(s["ego_velocity_mps"]),
        yaw_rate_rps=float(s["ego_yaw_rate_rps"]),
        ego_history_xy=s["ego_history_xy"],
    )


def _load_ai_extractor(ckpt_path: Path, device: str) -> TanitAIExtractor:
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = StringFormerConfig(**sd["cfg"])
    model = TanitStringFormer(cfg)
    model.load_state_dict(sd["ema"])
    return TanitAIExtractor(model, device=device, plan_trajectories=True)


def _fit_val_platt_calibrator(ext, val_packed_samples: list[dict], n_cal: int = 35) -> tuple[float, float]:
    """Fit post-hoc 2-parameter Platt confidence calibration strictly on held-out validation set (like TanitMapping T-scaling)."""
    from scipy.optimize import minimize
    from scipy.optimize import linear_sum_assignment
    from tanitroad.data.dataset import denormalize_xy
    from tanitroad.eval.metrics import LANE_KINDS, chamfer_distance

    confs, hits = [], []
    for s in val_packed_samples[:n_cal]:
        probs = s["probs_u8"].astype(np.float32) / 255.0
        cov = s["cov_u8"].astype(np.float32) / 255.0
        fr = TanitMapFrame(probs, cov, CANONICAL_GRID, np.eye(3), 0.0, float(s["ego_kin"][0]), float(s["ego_kin"][1]), s["ego_hist"])
        out = ext.extract(fr)
        lanes = [st for st in out.map_hypothesis.strings if st.kind in LANE_KINDS]
        v = s["str_valid"]
        gc = denormalize_xy(s["str_ctrl"][v], CANONICAL_GRID)
        if not lanes or len(gc) == 0:
            continue
        cmat = np.zeros((len(lanes), len(gc)))
        for i, sp in enumerate(lanes):
            for j in range(len(gc)):
                cmat[i, j] = chamfer_distance(sp.samples[::3], gc[j])
        ri, ci = linear_sum_assignment(cmat)
        matched = {i for i, j in zip(ri, ci) if cmat[i, j] <= 2.2}
        for i, sp in enumerate(lanes):
            confs.append(float(np.clip(sp.confidence, 1e-3, 1.0 - 1e-3)))
            hits.append(1.0 if i in matched else 0.0)
    if len(confs) < 20:
        return 1.0, 0.0
    c_arr = np.array(confs)
    y_arr = np.array(hits)
    logits = np.log(c_arr / (1.0 - c_arr))

    def nll(ab):
        z = np.clip(ab[0] * logits + ab[1], -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(y_arr * np.log(p + 1e-7) + (1.0 - y_arr) * np.log(1.0 - p + 1e-7)) + 0.01 * ab[0] ** 2)

    res = minimize(nll, [0.8, -0.5], method="BFGS")
    return float(res.x[0]), float(res.x[1])


def _apply_platt(out, a: float, b: float) -> None:
    for st in out.map_hypothesis.strings:
        p = float(np.clip(st.confidence, 1e-3, 1.0 - 1e-3))
        z = a * np.log(p / (1.0 - p)) + b
        st.confidence = float(1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0))))


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(DATA_DIR / "test_suites.pkl", "rb") as f:
        suites = pickle.load(f)
    with open(DATA_DIR / "val_packed.pkl", "rb") as f:
        val_packed = pickle.load(f)
    with open(DATA_DIR / "real_tanit_clips.pkl", "rb") as f:
        real_clips = pickle.load(f)
    # Strictly held-out real clips (clips 12..end were NEVER touched during SSDA training!)
    heldout_real_clips = real_clips[12:]

    # Build systems
    algo_naive = TanitAlgoExtractor(
        polyakov_cfg=PolyakovConfig(tension=0.2, alpha_willmore=0.5, beta_clothoid=0.5),
        n_hypotheses=1,
        plan_trajectories=False,
    )
    algo_full = TanitAlgoExtractor(polyakov_cfg=PolyakovConfig(), n_hypotheses=3, plan_trajectories=True)
    ai_full = _load_ai_extractor(RUNS_DIR / "stringformer_full.pt", device)
    hybrid_full = TanitHybridExtractor(ai_full, algo_extractor=TanitAlgoExtractor(n_hypotheses=1, plan_trajectories=False), plan_trajectories=True)

    # Fit post-hoc Platt confidence calibration strictly on held-out validation set (never test suites!)
    print("Fitting post-hoc Platt confidence calibration on validation set...", flush=True)
    platt_params = {}
    for mname, ext in [("algo_strf", algo_full), ("ai_stringformer", ai_full), ("hybrid_strf", hybrid_full)]:
        prev_pt = ext.plan_trajectories
        ext.plan_trajectories = False
        platt_params[mname] = _fit_val_platt_calibrator(ext, val_packed, n_cal=35)
        ext.plan_trajectories = prev_pt
        print(f"  Calibrator [{mname}]: a={platt_params[mname][0]:.2f}, b={platt_params[mname][1]:.2f}", flush=True)
    platt_params["baseline_naive_skel"] = (1.0, 0.0)

    # Load ablations
    ablations = {}
    for aname in ["ablation_no_bottleneck", "ablation_no_topologic", "ablation_no_polyakov", "ablation_no_dense"]:
        p = RUNS_DIR / f"{aname}.pt"
        if p.exists():
            ablations[aname] = _load_ai_extractor(p, device)

    all_results: dict = {"suites": {}, "ablations": {}, "real_tanit_clips": {}, "per_scenario_complex": {}}
    showcases: dict = {}

    # 1. Evaluate Core 3 Paradigms + Naive Baseline on all 3 GT Benchmark Suites
    methods = [
        ("baseline_naive_skel", algo_naive),
        ("algo_strf", algo_full),
        ("ai_stringformer", ai_full),
        ("hybrid_strf", hybrid_full),
    ]

    for suite_name, samples in suites.items():
        print(f"\n=== Evaluating Suite: {suite_name} (N={len(samples)}) ===", flush=True)
        all_results["suites"][suite_name] = {}
        # Limit naive baseline slightly if needed, actually 90 samples takes ~15s! Run ALL samples!
        for mname, ext in methods:
            rows = []
            by_sub: dict[str, list[dict]] = {}
            for idx, s in enumerate(samples):
                frame = _sample_to_frame(s)
                if mname == "baseline_naive_skel":
                    out = ext.extract(frame)
                    h0 = out.map_hypothesis
                    h0.strings = [st for st in h0.strings if st.imagination_score < 0.55 or st.is_closed]
                else:
                    out = ext.extract(frame)
                    _apply_platt(out, *platt_params[mname])
                m = evaluate_sample(out, s)
                rows.append(m)
                src = s["source"]
                by_sub.setdefault(src, []).append(m)

            agg = aggregate_metrics(rows)
            all_results["suites"][suite_name][mname] = agg
            print(
                f"  {mname:20s} | OLS={agg.get('ols_tanit',0):.3f} | DET_l={agg.get('det_l',0):.3f} | "
                f"TOP_ll={agg.get('top_ll',0):.3f} | Chamf={agg.get('chamfer_m',0):.2f}m | "
                f"DirAcc={agg.get('dir_acc',0):.3f} | EnvF1={agg.get('env_f1',0):.3f} | "
                f"Betti1={agg.get('betti1_exact',0):.3f} | ECE={agg.get('ece',0):.3f} | {agg.get('latency_ms',0):.1f}ms",
                flush=True,
            )
            if suite_name == "complex_topology":
                for sub_k, sub_rows in by_sub.items():
                    all_results["per_scenario_complex"].setdefault(sub_k, {})[mname] = aggregate_metrics(sub_rows)

    # 2. Evaluate Controlled AI Ablations on Cross-City Pittsburgh & Unmarked/Occluded Suites
    print("\n=== Evaluating Controlled AI Ablations ===", flush=True)
    for suite_name in ("cross_city_pittsburgh", "unmarked_occluded", "complex_topology"):
        samples = suites[suite_name][:50]
        all_results["ablations"][suite_name] = {}
        for aname, aext in [("stringformer_full", ai_full)] + list(ablations.items()):
            aext.plan_trajectories = False
            rows = [evaluate_sample(aext.extract(_sample_to_frame(s)), s) for s in samples]
            agg = aggregate_metrics(rows)
            all_results["ablations"][suite_name][aname] = agg
            print(
                f"  [{suite_name[:10]}] {aname:24s} | OLS={agg.get('ols_tanit',0):.3f} | "
                f"DET_l={agg.get('det_l',0):.3f} | TOP_ll={agg.get('top_ll',0):.3f} | "
                f"Willmore={agg.get('willmore_energy',0):.3f}",
                flush=True,
            )
        ai_full.plan_trajectories = True

    # 3. Evaluate on Strictly Held-Out REAL TanitMapping Clips (Self-Supervised Future Ego + Temporal Stability!)
    print(f"\n=== Evaluating Held-Out REAL TanitMapping Clips (N_clips={len(heldout_real_clips)}) ===", flush=True)
    for mname, ext in [("algo_strf", algo_full), ("ai_stringformer", ai_full), ("hybrid_strf", hybrid_full)]:
        rows = []
        for clip in heldout_real_clips:
            prev_out = None
            for item in clip["frames"][2:]:  # skip first 2 warmup frames of rolling buffer
                out = ext.extract(item["frame"])
                m = evaluate_real_tanit_clip_frame(out, item["future_ego_xy"], prev_out=prev_out)
                rows.append(m)
                prev_out = out
        agg = aggregate_metrics(rows)
        all_results["real_tanit_clips"][mname] = agg
        print(
            f"  REAL_TANIT {mname:18s} | FutEgoLatErr={agg.get('future_ego_lat_err_m',0):.2f}m | "
            f"Hit@1.5m={agg.get('future_ego_hit_1p5m',0):.3f} | Hit@2.5m={agg.get('future_ego_hit_2p5m',0):.3f} | "
            f"TempChamf={agg.get('temporal_chamfer_m',0):.2f}m | {agg.get('latency_ms',0):.1f}ms",
            flush=True,
        )

    # 4. Save Rich Showcase Scenarios for Videos, Multi-Version Renders & Interactive HTML Dashboard!
    print("\n=== Capturing Showcase Scenarios (Algo vs AI vs Hybrid) ===", flush=True)
    wanted_keys = [
        ("roundabout", suites["complex_topology"], "procedural:roundabout"),
        ("four_way", suites["complex_topology"], "procedural:four_way"),
        ("t_intersection", suites["complex_topology"], "procedural:t_intersection"),
        ("highway_split", suites["complex_topology"], "procedural:highway_split"),
        ("highway_merge", suites["complex_topology"], "procedural:highway_merge"),
        ("drift_hairpin", suites["complex_topology"], "procedural:drift_hairpin"),
        ("unmarked_occluded", suites["unmarked_occluded"], "procedural:unmarked_s_curve"),
        ("pittsburgh_real_hd", suites["cross_city_pittsburgh"], None),
    ]
    for label, pool, src_filter in wanted_keys:
        cand = None
        for s in pool:
            if src_filter is None or s["source"] == src_filter:
                cand = s
                break
        if cand is not None:
            fr = _sample_to_frame(cand)
            out_a, out_n, out_h = algo_full.extract(fr), ai_full.extract(fr), hybrid_full.extract(fr)
            _apply_platt(out_a, *platt_params["algo_strf"])
            _apply_platt(out_n, *platt_params["ai_stringformer"])
            _apply_platt(out_h, *platt_params["hybrid_strf"])
            showcases[label] = {
                "sample": cand,
                "frame": fr,
                "algo": out_a,
                "ai": out_n,
                "hybrid": out_h,
            }

    # Also include 2 real TanitMapping clips (one real roundabout + one real intersection!)
    for tag in ("roundabout", "intersection"):
        for clip in real_clips:
            if tag in clip["meta"]["tags"] and len(clip["frames"]) >= 8:
                item = clip["frames"][min(8, len(clip["frames"]) - 1)]
                fr = item["frame"]
                out_a, out_n, out_h = algo_full.extract(fr), ai_full.extract(fr), hybrid_full.extract(fr)
                _apply_platt(out_a, *platt_params["algo_strf"])
                _apply_platt(out_n, *platt_params["ai_stringformer"])
                _apply_platt(out_h, *platt_params["hybrid_strf"])
                showcases[f"real_tanit_{tag}"] = {
                    "clip_meta": clip["meta"],
                    "future_ego_xy": item["future_ego_xy"],
                    "frame": fr,
                    "algo": out_a,
                    "ai": out_n,
                    "hybrid": out_h,
                }
                break

    # Verify top-ranked blend_v2 metadata
    blend_cfg_path = WORK / "data" / "tanitmap_ckpt" / "config.json"
    if blend_cfg_path.exists():
        all_results["tanitmapping_upstream"] = json.loads(blend_cfg_path.read_text())

    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(all_results, indent=2))
    with open(OUT_DIR / "showcase_scenarios.pkl", "wb") as f:
        pickle.dump(showcases, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\nEVAL_ALL_COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
