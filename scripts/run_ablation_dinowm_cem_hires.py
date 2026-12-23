"""Step 6 Ablation 3: High-resolution CEM planning evaluation on DINO-WM PushT.

Eliminates the 1/8 (12.5%) CEM flip-rate discretization in the main DINO-WM run
by expanding the planning benchmark to M=24 held-out test states x K_c=8 candidate
action sequences (4.17% flip-rate resolution, 3x finer) across all 5 PushT
concepts, comparing Clean vs. LEACE (Regime 1 & Regime 2) against 10-draw
Rand-PCA matched nulls using F.scaled_dot_product_attention.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr

from scripts.run_dinowm_experiments import collect_pusht_dinowm, make_hook
from src.erasure import fit_leace, sample_null_erasers
from src.models.dinowm import DINOWMEraserHook, FrozenDINOWM
from src.probing import split_by_episode_id
from src.stats import compute_ces


@torch.no_grad()
def evaluate_cem_only(
    model: FrozenDINOWM,
    p_hist_ev: torch.Tensor,
    prop_hist_ev: torch.Tensor,
    cem_idx: np.ndarray,
    cand_acts: torch.Tensor,
    p_goal_cem: torch.Tensor,
    clean_costs: torch.Tensor,
    hook: DINOWMEraserHook | None,
    regime: str,
) -> Dict[str, float]:
    M, K_c, _, _ = cand_acts.shape
    costs = torch.empty((M, K_c), dtype=torch.float32)
    for i in range(M):
        ph = p_hist_ev[cem_idx[i]].unsqueeze(0).expand(K_c, -1, -1, -1)
        pr = prop_hist_ev[cem_idx[i]].unsqueeze(0).expand(K_c, -1, -1)
        out_i = model.rollout_visual(ph, pr, cand_acts[i], hook=hook, regime=regime)[:, -1]
        costs[i] = torch.mean((out_i - p_goal_cem[i].unsqueeze(0)) ** 2, dim=(1, 2))

    top1_clean = clean_costs.argmin(dim=1)
    top1_cur = costs.argmin(dim=1)
    flip_rate = float((top1_cur != top1_clean).float().mean().item())

    c_clean, c_cur = clean_costs.numpy(), costs.numpy()
    rhos = [float(spearmanr(c_clean[i], c_cur[i]).statistic) for i in range(M)]
    rhos = [r for r in rhos if np.isfinite(r)]
    mean_rho = float(np.mean(rhos)) if rhos else 0.0

    best_clean_c = clean_costs.gather(1, top1_clean.unsqueeze(1)).squeeze(1)
    chosen_clean_c = clean_costs.gather(1, top1_cur.unsqueeze(1)).squeeze(1)
    plan_regret = float(torch.mean(chosen_clean_c - best_clean_c).item())

    return {
        "cem_flip_rate": flip_rate,
        "cem_spearman_rho": mean_rho,
        "cem_plan_regret": plan_regret,
    }


def main() -> None:
    os.makedirs("results/ablations", exist_ok=True)
    out_path = "results/ablations/dinowm_cem_hires.json"
    t_start = time.time()

    model = FrozenDINOWM("data/checkpoints/dinowm/dino_wm_pusht.pth.tar")
    data = collect_pusht_dinowm(model, n_episodes=60, n_chunks=8, frameskip=5, seed=123)

    ep_ids = data["ep_ids"]
    tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)
    X_tr = data["pooled"][tr_mask]
    concepts_tr = {k: v[tr_mask] for k, v in data["concepts"].items()}

    test_ep_set = set(np.unique(ep_ids[te_mask]).tolist())
    win_te_mask = np.isin(data["win_ep"], list(test_ep_set))
    p_hist_ev = torch.from_numpy(data["win_p_hist"][win_te_mask])
    prop_hist_ev = torch.from_numpy(data["win_prop_hist"][win_te_mask])
    act_seq_ev = torch.from_numpy(data["win_act_seq"][win_te_mask])
    p_goal_te = torch.from_numpy(data["win_p_goal"][win_te_mask])

    rng = np.random.default_rng(77)
    M = min(24, len(p_hist_ev))
    K_c = 8
    cem_idx = rng.choice(len(p_hist_ev), size=M, replace=False)
    base_acts = act_seq_ev[cem_idx]
    noise = torch.from_numpy(rng.normal(0.0, 0.15, size=(M, K_c, 4, 10)).astype(np.float32))
    cand_acts = (base_acts.unsqueeze(1) + noise).clamp(0.0, 1.0)
    cand_acts[:, 0] = base_acts
    p_goal_cem = p_goal_te[cem_idx]

    print(f"=== DINO-WM High-Resolution CEM Ablation (M={M}, K_c={K_c}, flip_step={1/M:.4f}) ===")
    with torch.no_grad():
        clean_costs = torch.empty((M, K_c), dtype=torch.float32)
        for i in range(M):
            ph = p_hist_ev[cem_idx[i]].unsqueeze(0).expand(K_c, -1, -1, -1)
            pr = prop_hist_ev[cem_idx[i]].unsqueeze(0).expand(K_c, -1, -1)
            out_i = model.rollout_visual(ph, pr, cand_acts[i])[:, -1]
            clean_costs[i] = torch.mean((out_i - p_goal_cem[i].unsqueeze(0)) ** 2, dim=(1, 2))

    # Prioritize core spatial concepts first, then remaining two
    concept_order = ["block_pos", "agent_pos", "agent_to_block", "block_angle", "agent_vel"]
    results: Dict[str, object] = {}

    for cname in concept_order:
        tc0 = time.time()
        Y_tr = concepts_tr[cname]
        er_leace = fit_leace(X_tr, Y_tr, constrain_cov_trace=True)
        hook_leace = make_hook(er_leace)

        m_r1 = evaluate_cem_only(model, p_hist_ev, prop_hist_ev, cem_idx, cand_acts, p_goal_cem, clean_costs, hook_leace, "t0")
        m_r2 = evaluate_cem_only(model, p_hist_ev, prop_hist_ev, cem_idx, cand_acts, p_goal_cem, clean_costs, hook_leace, "every_step")

        null_sets = sample_null_erasers(X_tr, er_leace, n_draws=10, seed=555)
        null_rec: Dict[str, List[float]] = {"cem_flip_rate": [], "cem_spearman_rho": [], "cem_plan_regret": []}
        for er_n in null_sets["Rand-PCA"]:
            mn = evaluate_cem_only(model, p_hist_ev, prop_hist_ev, cem_idx, cand_acts, p_goal_cem, clean_costs, make_hook(er_n), "t0")
            for k in null_rec:
                null_rec[k].append(mn[k])

        ces_flip = vars(compute_ces(0.0, m_r1["cem_flip_rate"], null_rec["cem_flip_rate"], True))
        ces_reg = vars(compute_ces(0.0, m_r1["cem_plan_regret"], null_rec["cem_plan_regret"], True))

        results[cname] = {
            "leace_r1": m_r1,
            "leace_r2": m_r2,
            "rand_pca_null_mean": {k: float(np.mean(v)) for k, v in null_rec.items()},
            "rand_pca_null_std": {k: float(np.std(v, ddof=1)) for k, v in null_rec.items()},
            "ces_rand_pca": {
                "cem_flip_rate": ces_flip,
                "cem_plan_regret": ces_reg,
            },
            "elapsed_sec": round(time.time() - tc0, 1),
        }
        print(
            f"  [HiRes CEM M={M}] {cname:14s} ({time.time()-tc0:.0f}s) | "
            f"Flip R1={m_r1['cem_flip_rate']:.3f} R2={m_r2['cem_flip_rate']:.3f} "
            f"(PCA={np.mean(null_rec['cem_flip_rate']):.3f}, CES={ces_flip['ces_z']:+.2f}, p={ces_flip['p_exceeds_null']:.2f}) | "
            f"Reg R1={m_r1['cem_plan_regret']:.4f} (PCA={np.mean(null_rec['cem_plan_regret']):.4f}, CES={ces_reg['ces_z']:+.2f}, p={ces_reg['p_exceeds_null']:.2f}) | "
            f"Rho={m_r1['cem_spearman_rho']:.3f}"
        )

        # Incremental checkpoint save after each concept
        with open(out_path, "w") as f:
            json.dump(
                {
                    "model": "facebook/jepa-wms/dino_wm_pusht",
                    "M": M,
                    "K_c": K_c,
                    "n_null_draws": 10,
                    "concepts": results,
                    "elapsed_sec": round(time.time() - t_start, 2),
                },
                f,
                indent=2,
            )

    print(f"Saved {out_path} ({time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
