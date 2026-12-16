"""Inspect Colab GPU environment, nuPlan/NAVSIM Arrow HD map schema, TanitMapping blend_v2, and SAM3 GT shards."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

WORK = Path("/content/tanit_roadext")
WORK.mkdir(parents=True, exist_ok=True)
DATA = WORK / "data"
DATA.mkdir(parents=True, exist_ok=True)


def run_sh(cmd: str) -> str:
    out = subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT)
    return out.strip()


print("=== HARDWARE ===")
print(run_sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"))
print(run_sh("lscpu | grep -E 'Model name|CPU\\(s\\):' | head -n 4"))
print(run_sh("df -h /content | tail -n 1"))

# Install core packages if missing
pkgs = ["huggingface_hub", "pyarrow", "shapely", "scipy", "networkx", "scikit-image", "imageio[ffmpeg]", "einops", "timm"]
missing = []
for p in pkgs:
    mod = p.split("[")[0].replace("-", "_")
    if mod == "scikit_image":
        mod = "skimage"
    try:
        __import__(mod)
    except ImportError:
        missing.append(p)
if missing:
    print(f"Installing missing packages: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)

import pyarrow as pa
import pyarrow.ipc as ipc
from huggingface_hub import hf_hub_download

token = os.environ.get("HF_TOKEN")
assert token, "HF_TOKEN not set in Colab kernel environment!"

print("\n=== 1. DOWNLOADING NUPLAN / NAVSIM 4-CITY HD MAPS (kesai-labs/nuPlan) ===")
nuplan_dir = DATA / "nuplan_maps"
nuplan_dir.mkdir(parents=True, exist_ok=True)
cities = [
    "maps/nuplan/nuplan_us-pa-pittsburgh-hazelwood.arrow",
    "maps/nuplan/nuplan_sg-one-north.arrow",
    "maps/nuplan/nuplan_us-ma-boston.arrow",
    "maps/nuplan/nuplan_us-nv-las-vegas-strip.arrow",
]
for c in cities:
    p = hf_hub_download(repo_id="kesai-labs/nuPlan", filename=c, repo_type="dataset",
                        token=token, local_dir=str(nuplan_dir))
    print(f"Downloaded: {c} -> {Path(p).stat().st_size / 1e6:.1f} MB")

# Inspect schema of Pittsburgh map
pitt_path = nuplan_dir / cities[0]
try:
    with pa.memory_map(str(pitt_path), "r") as src:
        reader = ipc.open_file(src)
        table = reader.read_all()
except Exception:
    with pa.memory_map(str(pitt_path), "r") as src:
        reader = ipc.open_stream(src)
        table = reader.read_all()

print(f"\nPittsburgh Arrow table: {table.num_rows} rows, {table.num_columns} cols")
print("Schema:")
print(table.schema)
print("Metadata keys:", list((table.schema.metadata or {}).keys()))
for col in table.column_names[:15]:
    vals = table[col].slice(0, 3).to_pylist()
    s = str(vals)
    if len(s) > 220:
        s = s[:220] + "..."
    print(f"  col[{col}]: {s}")
if "layer" in table.column_names:
    import pyarrow.compute as pc
    vc = pc.value_counts(table["layer"]).to_pylist()
    print("Layer value counts:", vc)

print("\n=== 2. DOWNLOADING TANITMAPPING BEST-RANKED MODEL (Sayood/tanitmapping-blend-v2) ===")
ckpt_dir = DATA / "tanitmap_ckpt"
ckpt_dir.mkdir(parents=True, exist_ok=True)
for fn in ["config.json", "blend_v2.pt"]:
    p = hf_hub_download(repo_id="Sayood/tanitmapping-blend-v2", filename=fn, repo_type="model",
                        token=token, local_dir=str(ckpt_dir))
    print(f"Downloaded blend_v2/{fn}: {Path(p).stat().st_size / 1e6:.1f} MB")

import torch
sd = torch.load(str(ckpt_dir / "blend_v2.pt"), map_location="cpu", weights_only=False)
print("blend_v2.pt top-level keys:", list(sd.keys()))
print("blend config:", sd.get("blend"))
print("sources:", sd.get("sources"))

print("\n=== 3. DOWNLOADING SAMPLE REAL TANIT SAM3 GT SHARD + V8 LABELS (ROUNDABOUTS/INTERSECTIONS) ===")
sam_dir = DATA / "sam3_gt"
sam_dir.mkdir(parents=True, exist_ok=True)
manifest_p = hf_hub_download(repo_id="Sayood/tanitad-sam3-gt-v3", filename="SHARDS_INDEX.json",
                             repo_type="dataset", token=token, local_dir=str(sam_dir))
sidx = json.loads(Path(manifest_p).read_text())
print("SHARDS_INDEX keys:", list(sidx.keys())[:10], "sample:", str(sidx)[:300])

# Download 2 eval/train shards of real SAM3 GT maps + v8 eval labels
shard0 = hf_hub_download(repo_id="Sayood/tanitad-sam3-gt-v3", filename="shards/sam3_gt_v3_000.tar",
                         repo_type="dataset", token=token, local_dir=str(sam_dir))
print(f"Downloaded shard0: {Path(shard0).stat().st_size / 1e6:.1f} MB")
with tarfile.open(shard0, "r") as tf:
    names = tf.getnames()
    print(f"Shard0 contains {len(names)} files, first 5: {names[:5]}")
    tf.extract(names[0], path=str(sam_dir / "sample"))
    import numpy as np
    z = np.load(str(sam_dir / "sample" / names[0]))
    print("Sample npz keys:", list(z.keys()))
    for k in z.keys():
        arr = z[k]
        print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}")

# Also fetch v8 eval labels to find real roundabouts / intersections / crosswalks
v8_p = hf_hub_download(repo_id="Sayood/tanitad-v7-training-corpus", filename="labels/s2_labels_v8_eval.jsonl.gz",
                       repo_type="dataset", token=token, local_dir=str(DATA / "corpus"))
v8_tr = hf_hub_download(repo_id="Sayood/tanitad-v7-training-corpus", filename="labels/s2_labels_v8_train.jsonl.gz",
                        repo_type="dataset", token=token, local_dir=str(DATA / "corpus"))
sm_man = hf_hub_download(repo_id="Sayood/tanitad-v7-training-corpus", filename="semantic_maps/SEMANTIC_MAPS_MANIFEST.json",
                         repo_type="dataset", token=token, local_dir=str(DATA / "corpus"))
print("Downloaded corpus v8 eval/train labels + semantic maps manifest!")
print("INSPECT_DONE_OK")
