"""Step 6 Ablation 1: Full Closed-Loop Receding-Horizon MPPI Control on TD-MPC2.

Closes the open-loop MPPI proxy objection by evaluating full closed-loop MPPI
planning (Clean vs. LEACE Regime 1 vs. LEACE Regime 2 vs. Rand-PCA matched null)
on flagship Q1 (load-bearing) and Q2a (linearly inert) concepts across seeds 1-3:
  0: reacher-easy (pre_simnorm):  to_target (Q1) vs. joint_vel (Q2a)
  1: reacher-easy (post_simnorm): to_target (Q1) vs. joint_vel (Q2a)
  2: cheetah-run  (post_simnorm): forward_vel (Q1), torso_pitch (Q1) vs. torso_height (Q2a)

Supports parallel execution via --config-idx {0,1,2} with incremental checkpointing
and automatic merging into results/ablations/tdmpc2_mppi_cl.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

import numpy as np

from scripts.run_tdmpc2_experiments import (
    collect_trajectories,
    eval_closed_loop_mppi,
    make_hook,
)
from src.erasure import fit_leace, sample_null_erasers
from src.models.tdmpc2 import FrozenTDMPC2
from src.probing import split_by_episode_id
from src.stats import compute_ces


CONFIGS = [
    ("reacher", "easy", "pre_simnorm", ["to_target", "joint_vel"]),
    ("reacher", "easy", "post_simnorm", ["to_target", "joint_vel"]),
    ("cheetah", "run", "post_simnorm", ["forward_vel", "torso_pitch", "torso_height"]),
]


def try_merge_all() -> bool:
    merged: Dict[str, object] = {"configs": {}}
    total_sec = 0.0
    for idx in range(len(CONFIGS)):
        p = f"results/ablations/tdmpc2_mppi_cl_cfg{idx}.json"
        if not os.path.exists(p):
            return False
        try:
            with open(p) as f:
                d = json.load(f)
        except Exception:
            return False
        if d.get("status") != "complete":
            return False
        merged["configs"][d["cfg_key"]] = d["seeds"]
        total_sec = max(total_sec, float(d.get("elapsed_sec", 0.0)))

    merged["wall_elapsed_sec"] = round(total_sec, 1)
    out_path = "results/ablations/tdmpc2_mppi_cl.json"
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(merged, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\nMerged all 3 configs into {out_path}")
    return True


def run_config(cfg_idx: int, n_ep: int = 5, n_null_draws: int = 5, n_null_ep: int = 2) -> None:
    os.makedirs("results/ablations", exist_ok=True)
    dom, task, space, concepts = CONFIGS[cfg_idx]
    cfg_key = f"{dom}-{task}|{space}"
    ckpt_path = f"results/ablations/tdmpc2_mppi_cl_cfg{cfg_idx}.json"

    t0 = time.time()
    rec: Dict[str, object] = {
        "cfg_idx": cfg_idx,
        "cfg_key": cfg_key,
        "n_ep": n_ep,
        "n_null_draws": n_null_draws,
        "n_null_ep": n_null_ep,
        "status": "running",
        "seeds": {},
    }
    print(f"\n=== Closed-Loop MPPI Ablation [cfg {cfg_idx}]: {cfg_key} ===")

    for seed_id in (1, 2, 3):
        ts = time.time()
        model_ckpt = f"data/checkpoints/tdmpc2/dmcontrol/{dom}-{task}-{seed_id}.pt"
        model = FrozenTDMPC2(model_ckpt)
        data = collect_trajectories(dom, task, model, n_episodes=60, horizon_collect=5, stride=5, seed=seed_id)
        ep_ids = data["ep_ids"]
        tr_mask, _ = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)
        X_tr = data["h_pre" if space == "pre_simnorm" else "z_post"][tr_mask]

        clean_rets = eval_closed_loop_mppi(
            dom, task, model, None, "none", n_episodes=n_ep, seed_offset=8000 + 100 * seed_id
        )
        clean_mean = float(np.mean(clean_rets))
        seed_rec: Dict[str, object] = {
            "clean_mppi_mean": clean_mean,
            "clean_mppi_std": float(np.std(clean_rets, ddof=1)),
            "concepts": {},
        }
        rec["seeds"][f"s{seed_id}"] = seed_rec

        for cname in concepts:
            Y_tr = data["concepts"][cname][tr_mask]
            er = fit_leace(X_tr, Y_tr, constrain_cov_trace=True)
            hook = make_hook(er, space)

            r1_rets = eval_closed_loop_mppi(
                dom, task, model, hook, "t0", n_episodes=n_ep, seed_offset=8000 + 100 * seed_id
            )
            r2_rets = eval_closed_loop_mppi(
                dom, task, model, hook, "every_step", n_episodes=n_ep, seed_offset=8000 + 100 * seed_id
            )
            nulls = sample_null_erasers(X_tr, er, n_draws=n_null_draws, seed=1000 + seed_id)["Rand-PCA"]
            null_means_r1 = [
                float(
                    np.mean(
                        eval_closed_loop_mppi(
                            dom, task, model, make_hook(en, space), "t0",
                            n_episodes=n_null_ep, seed_offset=8000 + 100 * seed_id,
                        )
                    )
                )
                for en in nulls
            ]
            null_means_r2 = [
                float(
                    np.mean(
                        eval_closed_loop_mppi(
                            dom, task, model, make_hook(en, space), "every_step",
                            n_episodes=n_null_ep, seed_offset=8000 + 100 * seed_id,
                        )
                    )
                )
                for en in nulls
            ]
            ces_r1 = compute_ces(clean_mean, float(np.mean(r1_rets)), null_means_r1, higher_is_worse=False)
            ces_r2 = compute_ces(clean_mean, float(np.mean(r2_rets)), null_means_r2, higher_is_worse=False)

            seed_rec["concepts"][cname] = {
                "leace_r1_mean": float(np.mean(r1_rets)),
                "leace_r1_std": float(np.std(r1_rets, ddof=1)),
                "leace_r2_mean": float(np.mean(r2_rets)),
                "leace_r2_std": float(np.std(r2_rets, ddof=1)),
                "rand_pca_r1_mean": float(np.mean(null_means_r1)),
                "rand_pca_r1_std": float(np.std(null_means_r1, ddof=1)),
                "rand_pca_r2_mean": float(np.mean(null_means_r2)),
                "rand_pca_r2_std": float(np.std(null_means_r2, ddof=1)),
                "rand_pca_mean": float(np.mean(null_means_r1)),
                "rand_pca_std": float(np.std(null_means_r1, ddof=1)),
                "ces_r1": vars(ces_r1),
                "ces_r2": vars(ces_r2),
            }
            print(
                f"  [{cfg_key} s{seed_id}] {cname:13s} | Clean={clean_mean:6.1f} | "
                f"R1={np.mean(r1_rets):6.1f} vs NullR1={np.mean(null_means_r1):6.1f} (CES={ces_r1.ces_z:+.2f}, p={ces_r1.p_exceeds_null:.2f}) | "
                f"R2={np.mean(r2_rets):6.1f} vs NullR2={np.mean(null_means_r2):6.1f} (CES={ces_r2.ces_z:+.2f}, p={ces_r2.p_exceeds_null:.2f})"
            )
            # Incremental checkpoint after every concept
            rec["elapsed_sec"] = round(time.time() - t0, 1)
            with open(ckpt_path + ".tmp", "w") as f:
                json.dump(rec, f, indent=2)
            os.replace(ckpt_path + ".tmp", ckpt_path)

        seed_rec["elapsed_sec"] = round(time.time() - ts, 1)

    rec["status"] = "complete"
    rec["elapsed_sec"] = round(time.time() - t0, 1)
    with open(ckpt_path + ".tmp", "w") as f:
        json.dump(rec, f, indent=2)
    os.replace(ckpt_path + ".tmp", ckpt_path)
    print(f"Completed {ckpt_path} ({rec['elapsed_sec']}s)")
    try_merge_all()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-idx", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    if args.merge:
        try_merge_all()
        return
    if args.config_idx is not None:
        run_config(args.config_idx)
    else:
        for idx in range(len(CONFIGS)):
            run_config(idx)


if __name__ == "__main__":
    main()
