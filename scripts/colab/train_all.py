"""Train TanitAI-StringFormer (Full + 4 Publication Ablations + Self-Supervised Real-Clip Adaptation) on Colab GPU.

Trains on Tesla T4 with mixed precision (FP16), AdamW + cosine annealing + EMA weights:
  1. `stringformer_full`: Full TanitAI-StringFormer + Polyakov-Willmore loss + Self-Supervised Real-Clip DA
  2. `ablation_no_bottleneck`: Without Global Masked-Imagination Transformer Bottleneck
  3. `ablation_no_topologic`: Pure MLP connectivity (TopoMLP baseline) without geometric compatibility features
  4. `ablation_no_polyakov`: Without Polyakov-Willmore curvature & clothoid smoothness regularizer
  5. `ablation_no_dense`: Without multi-task dense String-Field & U(1) gauge supervision
"""
from __future__ import annotations

import copy
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/content/tanit_roadext/repo")

from tanitroad.ai.losses import StringFormerLoss, self_supervised_ego_future_loss
from tanitroad.ai.model import StringFormerConfig, TanitStringFormer
from tanitroad.data.dataset import PackedRoadDataset, normalize_xy, pack_frame_input
from tanitroad.tanit_bridge.grid import CANONICAL_GRID

WORK = Path("/content/tanit_roadext")
DATA_DIR = WORK / "data" / "packed_dataset"
RUNS_DIR = WORK / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
HF_BANK_REPO = "Sayood/tanitroad-checkpoints-v1"


def _hf_bank_upload(local_path: Path, remote_name: str) -> None:
    tok = os.environ.get("HF_TOKEN")
    if not tok or not local_path.exists():
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        api.create_repo(HF_BANK_REPO, repo_type="model", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_name, repo_id=HF_BANK_REPO, repo_type="model")
        print(f"  [HF-BANK] Backed up {remote_name} -> {HF_BANK_REPO}", flush=True)
    except Exception as exc:
        print(f"  [HF-BANK] Upload warning ({remote_name}): {exc}", flush=True)


def _hf_bank_restore(remote_name: str, local_path: Path) -> bool:
    if local_path.exists():
        return True
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        return False
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=HF_BANK_REPO, filename=remote_name, repo_type="model", token=tok, local_dir=str(local_path.parent))
        return Path(p).exists()
    except Exception:
        return False


def _prepare_real_ssda_bank(real_clips: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build (x_in, future_ego_uv) pairs from real TanitMapping clips for self-supervised domain adaptation."""
    bank = []
    for clip in real_clips[:12]:  # First 12 clips for SSDA; keep remaining 10 clips strictly held-out for real eval!
        for item in clip["frames"]:
            fut = item["future_ego_xy"]
            m = (fut[:, 0] >= 2.0) & (fut[:, 0] <= 65.0) & (np.abs(fut[:, 1]) <= 28.0)
            fut = fut[m]
            if len(fut) < 6:
                continue
            idx = np.linspace(0, len(fut) - 1, 16).astype(int)
            x_in = pack_frame_input(item["frame"])
            fut_uv = normalize_xy(fut[idx], CANONICAL_GRID)
            bank.append((x_in, fut_uv))
    return bank


def train_variant(
    name: str,
    cfg: StringFormerConfig,
    train_ds: PackedRoadDataset,
    val_ds: PackedRoadDataset,
    ssda_bank: list[tuple[np.ndarray, np.ndarray]],
    epochs: int = 24,
    batch_size: int = 24,
    lr: float = 5.5e-4,
    use_polyakov: bool = True,
    use_ssda: bool = True,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    model = TanitStringFormer(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    criterion = StringFormerLoss(use_polyakov=use_polyakov, use_dense_aux=cfg.use_dense_aux).to(device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    total_steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training [{name}] | params={n_params/1e6:.2f}M | epochs={epochs} | bs={batch_size} | steps={total_steps} ===", flush=True)

    history = []
    best_val = 1e9
    t_start = time.time()
    step = 0

    for ep in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            x = batch["x_in"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(x)
                ldict = criterion(out, batch)
                loss = ldict["total"]

                if use_ssda and ssda_bank and ep >= 4 and (step % 4 == 0):
                    idxs = np.random.choice(len(ssda_bank), size=min(4, len(ssda_bank)), replace=False)
                    rx = torch.from_numpy(np.stack([ssda_bank[i][0] for i in idxs])).to(device)
                    rf = torch.from_numpy(np.stack([ssda_bank[i][1] for i in idxs])).to(device)
                    rout = model(rx)
                    l_ssda = self_supervised_ego_future_loss(rout["ctrl_uv"], rout["cls_logits"], rf)
                    loss = loss + 0.35 * l_ssda

            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                sched.step()
            step += 1

            decay = min(0.995, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)

            tr_losses.append(float(ldict["total"].item()))

        if ep % 3 == 0 or ep == epochs or ep == 1:
            ema.eval()
            val_totals, val_geoms, val_topos = [], [], []
            with torch.no_grad():
                for vb in val_loader:
                    vx = vb["x_in"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        vout = ema(vx)
                        vld = criterion(vout, vb)
                    val_totals.append(float(vld["total"].item()))
                    val_geoms.append(float(vld["geom"].item()))
                    val_topos.append(float(vld["topo"].item()))
            v_tot = float(np.mean(val_totals))
            v_geo = float(np.mean(val_geoms))
            v_top = float(np.mean(val_topos))
            tr_m = float(np.mean(tr_losses))
            history.append({"epoch": ep, "train_loss": tr_m, "val_loss": v_tot, "val_geom": v_geo, "val_topo": v_top})
            print(
                f"  [{name}] ep {ep:02d}/{epochs} | train={tr_m:.3f} | val={v_tot:.3f} "
                f"(geom={v_geo:.3f}, topo={v_top:.3f}) | elapsed={time.time()-t_start:.0f}s",
                flush=True,
            )
            if v_tot < best_val:
                best_val = v_tot
                torch.save(
                    {"cfg": cfg.__dict__, "ema": ema.state_dict(), "val_loss": best_val, "epoch": ep, "history": history},
                    RUNS_DIR / f"{name}.pt",
                )

    del model, ema, opt, sched, train_loader, val_loader
    torch.cuda.empty_cache()
    return {"name": name, "params_M": n_params / 1e6, "best_val_loss": best_val, "elapsed_s": time.time() - t_start, "history": history}


def main() -> None:
    import argparse
    import gc

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="all", help="all | full | ablations")
    args = ap.parse_args()

    with open(DATA_DIR / "train_packed.pkl", "rb") as f:
        train_raw = pickle.load(f)
    with open(DATA_DIR / "val_packed.pkl", "rb") as f:
        val_raw = pickle.load(f)
    with open(DATA_DIR / "real_tanit_clips.pkl", "rb") as f:
        real_clips = pickle.load(f)
    ssda_bank = _prepare_real_ssda_bank(real_clips)
    del real_clips
    gc.collect()

    train_ds = PackedRoadDataset(train_raw, augment=True)
    val_ds = PackedRoadDataset(val_raw, augment=False)
    print(f"Loaded compact uint8 datasets (~0.65GB RAM!): train={len(train_ds)}, val={len(val_ds)}, ssda={len(ssda_bank)}", flush=True)

    import os
    sum_p = RUNS_DIR / "training_summary.json"
    _hf_bank_restore("training_summary.json", sum_p)
    summary = json.loads(sum_p.read_text()) if sum_p.exists() else []
    done_names = {s["name"] for s in summary}

    if args.only in ("all", "full"):
        ckpt_p = RUNS_DIR / "stringformer_full.pt"
        if not _hf_bank_restore("stringformer_full.pt", ckpt_p) or "stringformer_full" not in done_names:
            res = train_variant(
                "stringformer_full",
                StringFormerConfig(),
                train_ds, val_ds, ssda_bank, epochs=24, batch_size=24, use_polyakov=True, use_ssda=True,
            )
            summary = [s for s in summary if s["name"] != "stringformer_full"] + [res]
            sum_p.write_text(json.dumps(summary, indent=2))
            _hf_bank_upload(ckpt_p, "stringformer_full.pt")
            _hf_bank_upload(sum_p, "training_summary.json")
        else:
            print("Restored [stringformer_full] from HF bank!", flush=True)

    abl_map = {
        "abl1": [
            ("ablation_no_bottleneck", StringFormerConfig(use_imagination_bottleneck=False), True, True),
            ("ablation_no_topologic", StringFormerConfig(use_topologic_geom=False), True, True),
        ],
        "abl2": [
            ("ablation_no_polyakov", StringFormerConfig(), False, True),
            ("ablation_no_dense", StringFormerConfig(use_dense_aux=False), True, True),
        ],
    }
    if args.only in ("all", "ablations", "abl1", "abl2"):
        chosen = abl_map["abl1"] + abl_map["abl2"] if args.only in ("all", "ablations") else abl_map[args.only]
        for aname, acfg, upoly, ussda in chosen:
            ckpt_p = RUNS_DIR / f"{aname}.pt"
            if _hf_bank_restore(f"{aname}.pt", ckpt_p) and aname in done_names:
                print(f"Restored [{aname}] from HF bank!", flush=True)
                continue
            res = train_variant(aname, acfg, train_ds, val_ds, ssda_bank, epochs=12, batch_size=24, use_polyakov=upoly, use_ssda=ussda)
            summary = [s for s in summary if s["name"] != aname] + [res]
            sum_p.write_text(json.dumps(summary, indent=2))
            _hf_bank_upload(ckpt_p, f"{aname}.pt")
            _hf_bank_upload(sum_p, "training_summary.json")

    print("\nTRAINING_STAGE_COMPLETE_OK", flush=True)


if __name__ == "__main__":
    main()
