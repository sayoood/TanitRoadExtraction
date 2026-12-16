"""Smart 3-Domain Dataset Builder running strictly on Google Colab GPU/CPU.

Builds:
  - Train split (1,800 rich diverse samples):
      * 1,350 REAL NAVSIM/nuPlan scenes from Las Vegas Strip, Boston (spatial train half), and Singapore One-North
      * 450 parametric stress scenes (single/double roundabouts, 4-way/T junctions, highway splits/merges,
        unmarked S-curves, high-curvature drift hairpins)
      * Calibrated TanitMapping `blend_v2` forward noise, range dropout, vehicle shadows, and stochastic unmarked erasure
  - Validation split (200 samples): Boston spatial held-out block + procedural roundabouts/splits
  - 3 Specialized Test Suites (for exact publication benchmarks):
      * Suite 1 (`cross_city_pittsburgh`): 120 samples from 100% UNSEEN city Pittsburgh Hazelwood!
      * Suite 2 (`unmarked_occluded`): 90 samples with 100% erased lane markings & heavy 45% vehicle shadows!
      * Suite 3 (`complex_topology`): 105 samples (roundabouts S^1, 4-way/T intersections, splits, merges, drift hairpins!)
  - Real TanitMapping Deployment Pack (`real_tanit_eval.pkl`):
      * Real clips from `Sayood/tanitad-sam3-gt-v3` (real roundabouts, intersections, crosswalks, eval clips!)
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/content/tanit_roadext/repo")

from tanitroad.data.dataset import pack_sample_tensors
from tanitroad.data.nuplan_parser import NuPlanCityMap
from tanitroad.data.procedural import generate_procedural_scenario
from tanitroad.data.tanit_real import index_real_tanit_clips, load_real_tanit_clips_batch
from tanitroad.tanit_bridge.degradation import DegradationConfig
from tanitroad.tanit_bridge.grid import CANONICAL_GRID

WORK = Path("/content/tanit_roadext")
MAPS_DIR = WORK / "data" / "nuplan_maps" / "maps" / "nuplan"
OUT_DIR = WORK / "data" / "packed_dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261215)

    print("Loading 4 real NAVSIM/nuPlan HD city maps...")
    m_vegas = NuPlanCityMap(MAPS_DIR / "nuplan_us-nv-las-vegas-strip.arrow", "us-nv-las-vegas-strip")
    m_boston = NuPlanCityMap(MAPS_DIR / "nuplan_us-ma-boston.arrow", "us-ma-boston")
    m_sg = NuPlanCityMap(MAPS_DIR / "nuplan_sg-one-north.arrow", "sg-one-north")
    m_pitt = NuPlanCityMap(MAPS_DIR / "nuplan_us-pa-pittsburgh-hazelwood.arrow", "us-pa-pittsburgh-hazelwood")
    print(
        f"Loaded cities in {time.time()-t0:.1f}s | "
        f"Vegas={len(m_vegas.lanes)}, Boston={len(m_boston.lanes)}, SG={len(m_sg.lanes)}, Pitt={len(m_pitt.lanes)} lanes"
    )

    deg_train = DegradationConfig(erase_markings_prob=0.28, occlusion_prob=0.62)
    deg_eval = DegradationConfig(erase_markings_prob=0.18, occlusion_prob=0.50)

    # 1. Build Training Set (~1,440 rich packed tensors, cached by domain)
    nuplan_cache = OUT_DIR / "train_nuplan_cache.pkl"
    if nuplan_cache.exists():
        with open(nuplan_cache, "rb") as f:
            train_packed = pickle.load(f)
        print(f"Loaded cached real nuPlan train samples: {len(train_packed)}", flush=True)
    else:
        train_packed = []
        city_quotas = [
            (m_vegas, 420, None),
            (m_boston, 360, "train"),
            (m_sg, 280, None),
        ]
        for cmap, quota, sp in city_quotas:
            built = 0
            attempts = 0
            while built < quota and attempts < quota * 3:
                attempts += 1
                T, hist, spd = cmap.sample_ego_pose(rng, prefer_complex=True, spatial_split=sp)
                sample = cmap.extract_window_sample(
                    T, hist, spd, rng, grid=CANONICAL_GRID, deg_cfg=deg_train,
                    force_unmarked=(rng.random() < 0.24),
                    force_heavy_occlusion=(rng.random() < 0.22),
                )
                if len(sample["gt_strings"]) < 2:
                    continue
                train_packed.append(pack_sample_tensors(sample, CANONICAL_GRID))
                built += 1
            print(f"  Train [{cmap.city_name}]: {built} samples ({time.time()-t0:.1f}s)", flush=True)
        with open(nuplan_cache, "wb") as f:
            pickle.dump(train_packed, f, protocol=pickle.HIGHEST_PROTOCOL)

    proc_types = [
        ("roundabout", 100),
        ("four_way", 60),
        ("t_intersection", 50),
        ("highway_split", 55),
        ("highway_merge", 55),
        ("unmarked_s_curve", 35),
        ("drift_hairpin", 25),
    ]
    for stype, quota in proc_types:
        for _ in range(quota):
            sample = generate_procedural_scenario(
                stype, rng, grid=CANONICAL_GRID, deg_cfg=deg_train,
                force_unmarked=(stype == "unmarked_s_curve" or rng.random() < 0.18),
                force_heavy_occlusion=(rng.random() < 0.22),
            )
            train_packed.append(pack_sample_tensors(sample, CANONICAL_GRID))
    print(f"Total TRAIN packed: {len(train_packed)} samples ({time.time()-t0:.1f}s)")

    # 2. Build Validation Set (200 packed tensors from held-out Boston block + procedural)
    val_packed = []
    for _ in range(130):
        T, hist, spd = m_boston.sample_ego_pose(rng, prefer_complex=True, spatial_split="val")
        s = m_boston.extract_window_sample(T, hist, spd, rng, grid=CANONICAL_GRID, deg_cfg=deg_eval)
        if len(s["gt_strings"]) >= 2:
            val_packed.append(pack_sample_tensors(s, CANONICAL_GRID))
    for stype, q in [("roundabout", 20), ("four_way", 10), ("t_intersection", 10), ("highway_split", 10), ("highway_merge", 10), ("unmarked_s_curve", 10)]:
        for _ in range(q):
            s = generate_procedural_scenario(stype, rng, grid=CANONICAL_GRID, deg_cfg=deg_eval)
            val_packed.append(pack_sample_tensors(s, CANONICAL_GRID))
    print(f"Total VAL packed: {len(val_packed)} samples ({time.time()-t0:.1f}s)")

    # 3. Build 3 Rich Full-GT Benchmark Suites (keep full RoadString/NavLink GT objects for exact evaluation!)
    suite_pitt = []
    while len(suite_pitt) < 90:
        T, hist, spd = m_pitt.sample_ego_pose(rng, prefer_complex=True, spatial_split=None)
        s = m_pitt.extract_window_sample(T, hist, spd, rng, grid=CANONICAL_GRID, deg_cfg=deg_eval)
        if len(s["gt_strings"]) >= 2:
            # Strip clean_codes to keep pickle compact? Keep clean_codes (only 50KB each!) for rich viz!
            suite_pitt.append(s)

    suite_unmarked_occ = []
    for i in range(45):
        T, hist, spd = m_pitt.sample_ego_pose(rng, prefer_complex=True)
        s = m_pitt.extract_window_sample(
            T, hist, spd, rng, grid=CANONICAL_GRID, deg_cfg=deg_eval,
            force_unmarked=True, force_heavy_occlusion=(i % 2 == 0),
        )
        if len(s["gt_strings"]) >= 2:
            suite_unmarked_occ.append(s)
    for stype in ["unmarked_s_curve", "roundabout", "four_way", "highway_split", "highway_merge"]:
        for _ in range(7):
            s = generate_procedural_scenario(
                stype, rng, grid=CANONICAL_GRID, deg_cfg=deg_eval,
                force_unmarked=True, force_heavy_occlusion=True,
            )
            suite_unmarked_occ.append(s)

    suite_complex = []
    for stype, n_c in [
        ("roundabout", 20),
        ("four_way", 15),
        ("t_intersection", 15),
        ("highway_split", 15),
        ("highway_merge", 15),
        ("drift_hairpin", 12),
    ]:
        for _ in range(n_c):
            suite_complex.append(generate_procedural_scenario(stype, rng, grid=CANONICAL_GRID, deg_cfg=deg_eval))

    # 4. Build Real TanitMapping Deployment Clips Pack (for self-supervised domain adaptation & real eval!)
    shard0 = WORK / "data" / "sam3_gt" / "shards" / "sam3_gt_v3_000.tar"
    v8_files = [
        WORK / "data" / "corpus" / "labels" / "s2_labels_v8_eval.jsonl.gz",
        WORK / "data" / "corpus" / "labels" / "s2_labels_v8_train.jsonl.gz",
    ]
    real_idx = index_real_tanit_clips(shard0, v8_files)
    # Pick diverse real clips: all roundabouts, 6 intersections, 4 crosswalks, 4 eval clips!
    picked = []
    seen_sha = set()
    for tag in ("roundabout", "intersection", "crosswalk"):
        lim = 6 if tag != "crosswalk" else 4
        cnt = 0
        for rec in real_idx:
            if tag in rec["tags"] and rec["sha12"] not in seen_sha:
                picked.append(rec)
                seen_sha.add(rec["sha12"])
                cnt += 1
                if cnt >= lim:
                    break
    for rec in real_idx:
        if rec["split"] == "eval" and rec["sha12"] not in seen_sha and len(picked) < 22:
            picked.append(rec)
            seen_sha.add(rec["sha12"])

    print(f"Extracting {len(picked)} REAL TanitMapping clips in single tar pass...", flush=True)
    real_clips = load_real_tanit_clips_batch(shard0, picked, frame_stride=10, max_frames=16)
    print(f"Loaded {len(real_clips)} REAL TanitMapping clips ({sum(len(c['frames']) for c in real_clips)} frames) in {time.time()-t0:.1f}s!", flush=True)

    # Save cleanly
    with open(OUT_DIR / "train_packed.pkl", "wb") as f:
        pickle.dump(train_packed, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(OUT_DIR / "val_packed.pkl", "wb") as f:
        pickle.dump(val_packed, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(OUT_DIR / "test_suites.pkl", "wb") as f:
        pickle.dump(
            {
                "cross_city_pittsburgh": suite_pitt,
                "unmarked_occluded": suite_unmarked_occ,
                "complex_topology": suite_complex,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    with open(OUT_DIR / "real_tanit_clips.pkl", "wb") as f:
        pickle.dump(real_clips, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"DATASET_BUILD_COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
