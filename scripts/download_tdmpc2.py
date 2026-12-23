"""Download frozen TD-MPC2 5M DMControl checkpoints from Hugging Face Hub."""

from __future__ import annotations

import os
import ssl
import certifi
import httpx2
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import set_client_factory

TASKS = ["pendulum-swingup", "cartpole-swingup", "reacher-easy", "cheetah-run"]
SEEDS = [1, 2, 3]
REPO_ID = "nicklashansen/tdmpc2"
OUT_DIR = "data/checkpoints/tdmpc2"


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    set_client_factory(lambda: httpx2.Client(verify=ctx, follow_redirects=True, timeout=60.0))

    for task in TASKS:
        for seed in SEEDS:
            fname = f"{task}-{seed}.pt"
            dst = os.path.join(OUT_DIR, fname)
            if os.path.exists(dst):
                print(f"Cached: {dst}")
                continue
            path = hf_hub_download(
                repo_id=REPO_ID,
                filename=f"dmcontrol/{fname}",
                local_dir=OUT_DIR,
            )
            print(f"Downloaded: {path} ({os.path.getsize(path) / 1e6:.2f} MB)")

    sample = os.path.join(OUT_DIR, "dmcontrol", "cartpole-swingup-1.pt")
    if not os.path.exists(sample):
        sample = os.path.join(OUT_DIR, "cartpole-swingup-1.pt")
    ckpt = torch.load(sample, map_location="cpu", weights_only=False)
    print("\n=== Top-level keys ===", list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt))
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    print(f"Total state_dict tensors: {len(sd)}")
    for k, v in list(sd.items())[:45]:
        print(f"  {k}: {tuple(v.shape)} ({v.dtype})")


if __name__ == "__main__":
    main()
