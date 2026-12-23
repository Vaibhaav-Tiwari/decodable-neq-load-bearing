"""Download frozen LeWM checkpoints (quentinll/lewm-*) and inspect config + state_dict."""

from __future__ import annotations

import json
import os
import ssl
import certifi
import httpx2
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import set_client_factory

REPOS = [
    ("pusht", "quentinll/lewm-pusht"),
    ("tworooms", "quentinll/lewm-tworooms"),
    ("reacher", "quentinll/lewm-reacher"),
]
OUT_DIR = "data/checkpoints/lewm"


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    set_client_factory(lambda: httpx2.Client(verify=ctx, follow_redirects=True, timeout=60.0))

    for name, repo in REPOS:
        sub = os.path.join(OUT_DIR, name)
        os.makedirs(sub, exist_ok=True)
        for fname in ["config.json", "weights.pt"]:
            dst = os.path.join(sub, fname)
            if not os.path.exists(dst):
                p = hf_hub_download(repo_id=repo, filename=fname, local_dir=sub)
                print(f"Downloaded {name}/{fname} ({os.path.getsize(p)/1e6:.2f} MB)")
            else:
                print(f"Cached {name}/{fname}")

    with open(os.path.join(OUT_DIR, "pusht", "config.json")) as f:
        print("\n=== pusht config.json ===")
        print(json.dumps(json.load(f), indent=2))

    ckpt = torch.load(os.path.join(OUT_DIR, "pusht", "weights.pt"), map_location="cpu", weights_only=False)
    print("\n=== pusht weights.pt top-level ===")
    if isinstance(ckpt, dict):
        print("keys:", list(ckpt.keys())[:20])
        sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
    else:
        sd = ckpt
    print(f"Total tensors: {len(sd)}")
    for k, v in list(sd.items())[:35]:
        print(f"  {k}: {tuple(v.shape) if hasattr(v, 'shape') else type(v)}")
    print("  ...")
    for k, v in list(sd.items())[-15:]:
        print(f"  {k}: {tuple(v.shape) if hasattr(v, 'shape') else type(v)}")


if __name__ == "__main__":
    main()
