"""Download frozen DINO-WM PushT checkpoint from facebook/jepa-wms and inspect keys."""

from __future__ import annotations

import os
import ssl
import certifi
import httpx2
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import set_client_factory


def main() -> None:
    out_dir = "data/checkpoints/dinowm"
    os.makedirs(out_dir, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    set_client_factory(lambda: httpx2.Client(verify=ctx, follow_redirects=True, timeout=120.0))

    p = hf_hub_download(
        repo_id="facebook/jepa-wms",
        filename="dino_wm_pusht.pth.tar",
        local_dir=out_dir,
    )
    print(f"Downloaded {p} ({os.path.getsize(p)/1e6:.1f} MB)")
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    print("Top-level keys:", list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt))
    for k in list(ckpt.keys()):
        v = ckpt[k]
        if isinstance(v, dict):
            print(f"  [{k}] dict with {len(v)} keys, sample:", [(sk, tuple(sv.shape) if hasattr(sv, 'shape') else type(sv).__name__) for sk, sv in list(v.items())[:12]])
        else:
            print(f"  [{k}]: {type(v).__name__}")


if __name__ == "__main__":
    main()
