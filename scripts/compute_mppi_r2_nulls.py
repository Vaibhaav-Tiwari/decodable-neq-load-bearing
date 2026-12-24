#!/usr/bin/env python3
"""Compute matched Regime-2 (every_step) Rand-PCA nulls for Ablation 1 closed-loop MPPI
and merge directly into results/ablations/tdmpc2_mppi_cl.json without re-running R1/clean.

Uses torch.set_num_threads(1) per worker to eliminate thread contention across 9 parallel workers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disabled")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from scripts.run_ablation_mppi_cl import CONFIGS
from scripts.run_tdmpc2_experiments import (
    collect_trajectories,
    eval_closed_loop_mppi,
    make_hook,
)
from src.erasure import fit_leace, sample_null_erasers
from src.models.tdmpc2 import FrozenTDMPC2
from src.probing import split_by_episode_id
from src.stats import compute_ces

JOBS = [(cfg_idx, seed_id) for cfg_idx in range(len(CONFIGS)) for seed_id in (1, 2, 3)]


def run_worker(worker_id: int, n_null_draws: int = 5, n_null_ep: int = 1) -> None:
    cfg_idx, seed_id = JOBS[worker_id]
    dom, task, space, concepts = CONFIGS[cfg_idx]
    cfg_key = f"{dom}-{task}|{space}"
    t0 = time.time()

    ckpt = f"data/checkpoints/tdmpc2/dmcontrol/{dom}-{task}-{seed_id}.pt"
    model = FrozenTDMPC2(ckpt)
    data = collect_trajectories(dom, task, model, n_episodes=60, horizon_collect=5, stride=5, seed=seed_id)
    tr_mask, _ = split_by_episode_id(data["ep_ids"], train_frac=0.5, seed=42)
    X_tr = data["h_pre" if space == "pre_simnorm" else "z_post"][tr_mask]

    out = {"cfg_key": cfg_key, "seed": f"s{seed_id}", "concepts": {}}
    for cname in concepts:
        Y_tr = data["concepts"][cname][tr_mask]
        er = fit_leace(X_tr, Y_tr, constrain_cov_trace=True)
        nulls = sample_null_erasers(X_tr, er, n_draws=n_null_draws, seed=1000 + seed_id)["Rand-PCA"]
        null_means_r2 = []
        for d_i, en in enumerate(nulls):
            rets = eval_closed_loop_mppi(
                dom, task, model, make_hook(en, space), "every_step",
                n_episodes=n_null_ep, seed_offset=8000 + 100 * seed_id,
            )
            null_means_r2.append(float(np.mean(rets)))
            print(f"[w{worker_id} {cfg_key} s{seed_id} {cname}] draw {d_i+1}/{n_null_draws} -> {np.mean(rets):.1f} ({time.time()-t0:.0f}s)", flush=True)
        out["concepts"][cname] = {
            "null_means_r2": null_means_r2,
            "rand_pca_r2_mean": float(np.mean(null_means_r2)),
            "rand_pca_r2_std": float(np.std(null_means_r2, ddof=1)),
        }
        print(
            f"[w{worker_id} {cfg_key} s{seed_id}] {cname:13s} | NullR2={np.mean(null_means_r2):6.1f} +/- {np.std(null_means_r2, ddof=1):5.1f}",
            flush=True,
        )

    out["elapsed_sec"] = round(time.time() - t0, 1)
    p = Path(f"/tmp/mppi_r2_null_w{worker_id}.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"[w{worker_id}] DONE in {out['elapsed_sec']}s", flush=True)


def merge_all() -> None:
    main_path = Path("results/ablations/tdmpc2_mppi_cl.json")
    d = json.loads(main_path.read_text())

    for w_id in range(len(JOBS)):
        wp = Path(f"/tmp/mppi_r2_null_w{w_id}.json")
        if not wp.exists():
            raise FileNotFoundError(f"Missing worker output: {wp}")
        wd = json.loads(wp.read_text())
        cfg_key = wd["cfg_key"]
        skey = wd["seed"]
        srec = d["configs"][cfg_key][skey]
        clean_mean = float(srec["clean_mppi_mean"])

        for cname, cnull in wd["concepts"].items():
            crec = srec["concepts"][cname]
            crec["rand_pca_r1_mean"] = crec.get("rand_pca_r1_mean", crec["rand_pca_mean"])
            crec["rand_pca_r1_std"] = crec.get("rand_pca_r1_std", crec["rand_pca_std"])
            crec["rand_pca_r2_mean"] = cnull["rand_pca_r2_mean"]
            crec["rand_pca_r2_std"] = cnull["rand_pca_r2_std"]
            ces_r2 = compute_ces(clean_mean, float(crec["leace_r2_mean"]), cnull["null_means_r2"], higher_is_worse=False)
            crec["ces_r2"] = vars(ces_r2)

    tmp = Path("results/ablations/tdmpc2_mppi_cl.json.tmp")
    tmp.write_text(json.dumps(d, indent=2))
    os.replace(tmp, main_path)

    print("\n=== Merged Regime-2 Matched-Null MPPI Summary (3-Seed Means) ===")
    for cfg_key, seeds in d["configs"].items():
        clean_m = np.mean([seeds[s]["clean_mppi_mean"] for s in ("s1", "s2", "s3")])
        for cname in seeds["s1"]["concepts"]:
            r1 = np.mean([seeds[s]["concepts"][cname]["leace_r1_mean"] for s in ("s1", "s2", "s3")])
            r2 = np.mean([seeds[s]["concepts"][cname]["leace_r2_mean"] for s in ("s1", "s2", "s3")])
            nr1 = np.mean([seeds[s]["concepts"][cname]["rand_pca_r1_mean"] for s in ("s1", "s2", "s3")])
            nr2 = np.mean([seeds[s]["concepts"][cname]["rand_pca_r2_mean"] for s in ("s1", "s2", "s3")])
            c1 = np.mean([seeds[s]["concepts"][cname]["ces_r1"]["ces_z"] for s in ("s1", "s2", "s3")])
            p1 = np.mean([seeds[s]["concepts"][cname]["ces_r1"]["p_exceeds_null"] for s in ("s1", "s2", "s3")])
            c2 = np.mean([seeds[s]["concepts"][cname]["ces_r2"]["ces_z"] for s in ("s1", "s2", "s3")])
            p2 = np.mean([seeds[s]["concepts"][cname]["ces_r2"]["p_exceeds_null"] for s in ("s1", "s2", "s3")])
            print(
                f"{cfg_key:26s} {cname:13s} | Clean={clean_m:5.1f} | "
                f"R1={r1:5.1f} vs NullR1={nr1:5.1f} (CES={c1:+6.2f}, p={p1:.2f}) | "
                f"R2={r2:5.1f} vs NullR2={nr2:5.1f} (CES={c2:+6.2f}, p={p2:.2f})"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, choices=list(range(len(JOBS))), default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_all()
    elif args.worker is not None:
        run_worker(args.worker)
    else:
        for w in range(len(JOBS)):
            run_worker(w)
        merge_all()
