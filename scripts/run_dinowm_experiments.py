"""Family 3 (DINO-WM) complete concept erasure experiment suite on PushT.

Evaluates frozen official facebook/jepa-wms/dino_wm_pusht.pth.tar (frozen DINOv2
ViT-S/14 256x384 spatial patches + 6-layer frame-causal ViT predictor + proprio
and action encoders) on live gym-pusht trajectories (strict 50/50 episode-ID split).
Applies channel-wise LEACE/SPLICE (P in R^{384x384}) identically across all 256
spatial patch tokens, contrasting spatial-patch frozen-encoder world models against
dense-vector world models (TD-MPC2 and LeWM).
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import gymnasium as gym
import gym_pusht  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from src.erasure import (
    LinearEraser,
    MahalanobisGuard,
    fit_leace,
    fit_splice,
    sample_null_erasers,
)
from src.models.dinowm import DINOWMEraserHook, FrozenDINOWM
from src.probing import (
    cross_concept_preservation_matrix,
    fit_nonlinear_probes,
    fit_ridge_probe,
    hewitt_liang_selectivity,
    split_by_episode_id,
)
from src.stats import classify_quadrant, compute_ces

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep_images(rgb_list: List[np.ndarray]) -> torch.Tensor:
    arr = np.stack(rgb_list, axis=0)
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def collect_pusht_dinowm(
    model: FrozenDINOWM,
    n_episodes: int = 60,
    n_chunks: int = 8,
    frameskip: int = 5,
    seed: int = 123,
) -> Dict[str, object]:
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    rng = np.random.default_rng(seed)

    all_pooled, all_ep = [], []
    concepts_accum: Dict[str, List[np.ndarray]] = {
        "agent_pos": [],
        "block_pos": [],
        "block_angle": [],
        "agent_to_block": [],
        "agent_vel": [],
    }
    win_p_hist, win_prop_hist, win_act_seq, win_p_fut, win_p_goal, win_ep = [], [], [], [], [], []
    win_concepts: Dict[str, List[np.ndarray]] = {k: [] for k in concepts_accum}

    t0 = time.time()
    for ep in range(n_episodes):
        obs, info = env.reset(seed=2000 + ep)
        ep_imgs = [env.render()]
        ep_acts_chunks = []

        def _extract(inf) -> Dict[str, np.ndarray]:
            ap = np.asarray(inf["pos_agent"], dtype=np.float64)
            bp = np.asarray(inf["block_pose"][:2], dtype=np.float64)
            th = float(inf["block_pose"][2])
            av = np.asarray(inf["vel_agent"], dtype=np.float64)
            return {
                "agent_pos": ap,
                "block_pos": bp,
                "block_angle": np.array([np.cos(th), np.sin(th)], dtype=np.float64),
                "agent_to_block": bp - ap,
                "agent_vel": av,
            }

        def _proprio(inf) -> np.ndarray:
            ap = np.asarray(inf["pos_agent"], dtype=np.float32) / 512.0
            av = np.asarray(inf["vel_agent"], dtype=np.float32) / 512.0
            return np.concatenate([ap, av], axis=0)

        ep_concepts = [_extract(info)]
        ep_proprios = [_proprio(info)]

        for ch in range(n_chunks):
            chunk_targets = []
            push_mode = rng.random() < 0.65
            bias = rng.normal(0.0, 45.0, size=2)
            for _ in range(frameskip):
                pos = info["pos_agent"].copy()
                blk = info["block_pose"][:2].copy()
                vec = ((blk + bias) - pos) if push_mode else rng.uniform(-120.0, 120.0, size=2)
                norm = np.linalg.norm(vec) + 1e-6
                step_vec = vec / norm * min(norm, rng.uniform(25.0, 65.0))
                tgt = np.clip(pos + step_vec, 16.0, 496.0).astype(np.float32)
                obs, _, term, trunc, info = env.step(tgt)
                chunk_targets.append(tgt / 512.0)
            ep_acts_chunks.append(np.concatenate(chunk_targets, axis=0))
            ep_imgs.append(env.render())
            ep_concepts.append(_extract(info))
            ep_proprios.append(_proprio(info))

        patches = model.encode_images(prep_images(ep_imgs)).numpy().astype(np.float32)
        pooled = patches.mean(axis=1).astype(np.float64)
        props_arr = np.stack(ep_proprios, axis=0).astype(np.float32)
        acts_arr = np.stack(ep_acts_chunks, axis=0).astype(np.float32)

        for i in range(len(ep_concepts)):
            all_pooled.append(pooled[i])
            all_ep.append(ep)
            for k in concepts_accum:
                concepts_accum[k].append(ep_concepts[i][k])

        t = 1
        win_p_hist.append(patches[t : t + 3])
        win_prop_hist.append(props_arr[t : t + 3])
        win_act_seq.append(acts_arr[t : t + 4])
        win_p_fut.append(patches[t + 3 : t + 5])
        win_p_goal.append(patches[-1])
        win_ep.append(ep)
        for k in win_concepts:
            win_concepts[k].append(ep_concepts[t + 2][k])

        if (ep + 1) % 20 == 0:
            print(f"  DINO-WM collected {ep+1}/{n_episodes} PushT episodes ({time.time() - t0:.1f}s)")

    env.close()
    return {
        "pooled": np.asarray(all_pooled, dtype=np.float64),
        "ep_ids": np.asarray(all_ep, dtype=np.int64),
        "concepts": {k: np.asarray(v, dtype=np.float64) for k, v in concepts_accum.items()},
        "win_p_hist": np.asarray(win_p_hist, dtype=np.float32),
        "win_prop_hist": np.asarray(win_prop_hist, dtype=np.float32),
        "win_act_seq": np.asarray(win_act_seq, dtype=np.float32),
        "win_p_fut": np.asarray(win_p_fut, dtype=np.float32),
        "win_p_goal": np.asarray(win_p_goal, dtype=np.float32),
        "win_ep": np.asarray(win_ep, dtype=np.int64),
        "win_concepts": {k: np.asarray(v, dtype=np.float64) for k, v in win_concepts.items()},
    }


def make_hook(eraser: LinearEraser) -> DINOWMEraserHook:
    return DINOWMEraserHook(
        proj=torch.from_numpy(eraser.proj.astype(np.float32)),
        mean=torch.from_numpy(eraser.mean_x.astype(np.float32)),
    )


@torch.no_grad()
def evaluate_dinowm_causal(
    model: FrozenDINOWM,
    p_hist_ev: torch.Tensor,
    prop_hist_ev: torch.Tensor,
    act_seq_ev: torch.Tensor,
    p_fut_ev: torch.Tensor,
    hook: DINOWMEraserHook | None,
    regime: str,
    cem_idx: np.ndarray,
    cand_acts: torch.Tensor,
    p_goal_cem: torch.Tensor,
    clean_costs: torch.Tensor,
    return_pooled_preds: bool = False,
) -> Dict[str, object]:
    preds_list = []
    bs = 10
    for i in range(0, len(p_hist_ev), bs):
        preds_list.append(
            model.rollout_visual(
                p_hist_ev[i : i + bs],
                prop_hist_ev[i : i + bs],
                act_seq_ev[i : i + bs],
                hook=hook,
                regime=regime,
            )
        )
    preds = torch.cat(preds_list, dim=0)
    rollout_mse = {
        f"H{h+1}": float(F.mse_loss(preds[:, h], p_fut_ev[:, h]).item())
        for h in range(2)
    }

    M, K_c, L, A = cand_acts.shape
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

    out: Dict[str, object] = {
        "rollout_mse": rollout_mse,
        "cem_flip_rate": flip_rate,
        "cem_spearman_rho": mean_rho,
        "cem_plan_regret": plan_regret,
    }
    if return_pooled_preds:
        out["pooled_preds"] = preds.mean(dim=2).numpy().astype(np.float64)
    return out


def main() -> None:
    os.makedirs("results/dinowm", exist_ok=True)
    t_start = time.time()
    model = FrozenDINOWM("data/checkpoints/dinowm/dino_wm_pusht.pth.tar")

    data = collect_pusht_dinowm(model, n_episodes=60, n_chunks=8, frameskip=5, seed=123)
    ep_ids = data["ep_ids"]
    tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)

    X_tr, X_te = data["pooled"][tr_mask], data["pooled"][te_mask]
    ep_tr, ep_te = ep_ids[tr_mask], ep_ids[te_mask]
    concepts_tr = {k: v[tr_mask] for k, v in data["concepts"].items()}
    concepts_te = {k: v[te_mask] for k, v in data["concepts"].items()}

    test_ep_set = set(np.unique(ep_te).tolist())
    win_te_mask = np.isin(data["win_ep"], list(test_ep_set))
    p_hist_ev = torch.from_numpy(data["win_p_hist"][win_te_mask])[:20]
    prop_hist_ev = torch.from_numpy(data["win_prop_hist"][win_te_mask])[:20]
    act_seq_ev = torch.from_numpy(data["win_act_seq"][win_te_mask])[:20]
    p_fut_ev = torch.from_numpy(data["win_p_fut"][win_te_mask])[:20]
    p_goal_te = torch.from_numpy(data["win_p_goal"][win_te_mask])[:20]
    win_ep_te = data["win_ep"][win_te_mask][:20]
    win_concepts_te = {k: v[win_te_mask][:20] for k, v in data["win_concepts"].items()}

    # 8 test states x 8 candidate action sequences for fast exact CEM ranking
    rng = np.random.default_rng(77)
    M = min(8, len(p_hist_ev))
    K_c = 8
    cem_idx = rng.choice(len(p_hist_ev), size=M, replace=False)
    base_acts = act_seq_ev[cem_idx]
    noise = torch.from_numpy(rng.normal(0.0, 0.15, size=(M, K_c, 4, 10)).astype(np.float32))
    cand_acts = (base_acts.unsqueeze(1) + noise).clamp(0.0, 1.0)
    cand_acts[:, 0] = base_acts
    p_goal_cem = p_goal_te[cem_idx]

    with torch.no_grad():
        clean_costs = torch.empty((M, K_c), dtype=torch.float32)
        for i in range(M):
            ph = p_hist_ev[cem_idx[i]].unsqueeze(0).expand(K_c, -1, -1, -1)
            pr = prop_hist_ev[cem_idx[i]].unsqueeze(0).expand(K_c, -1, -1)
            out_i = model.rollout_visual(ph, pr, cand_acts[i])[:, -1]
            clean_costs[i] = torch.mean((out_i - p_goal_cem[i].unsqueeze(0)) ** 2, dim=(1, 2))

    clean_metrics = evaluate_dinowm_causal(
        model, p_hist_ev, prop_hist_ev, act_seq_ev, p_fut_ev, None, "none",
        cem_idx, cand_acts, p_goal_cem, clean_costs,
    )
    print("Clean DINO-WM PushT rollout:", clean_metrics["rollout_mse"])

    guard = MahalanobisGuard.fit(X_tr)
    concept_names = list(concepts_tr.keys())
    leace_erasers: Dict[str, LinearEraser] = {}
    splice_erasers: Dict[str, LinearEraser] = {}
    concept_results: Dict[str, object] = {}
    rand_rank_cache: Dict[int, Dict[str, List[float]]] = {}

    for cname in concept_names:
        tc0 = time.time()
        Y_tr, Y_te = concepts_tr[cname], concepts_te[cname]
        sel = hewitt_liang_selectivity(X_tr, Y_tr, X_te, Y_te, ep_tr, ep_te, n_draws=10, seed=42)

        er_leace = fit_leace(X_tr, Y_tr, constrain_cov_trace=True)
        leace_erasers[cname] = er_leace

        base_others = [k for k in ("agent_pos", "block_pos", "block_angle", "agent_vel") if k != cname]
        if cname == "agent_to_block":
            base_others = ["block_angle", "agent_vel"]
        Y_pres_tr = np.concatenate([concepts_tr[k] for k in base_others], axis=1)
        er_splice = fit_splice(X_tr, Y_tr, Y_pres_tr, constrain_cov_trace=True)
        splice_erasers[cname] = er_splice

        X_tr_er, X_te_er = er_leace(X_tr), er_leace(X_te)
        post_lin = fit_ridge_probe(X_tr_er, Y_tr, X_te_er, Y_te)
        post_nl = fit_nonlinear_probes(X_tr_er, Y_tr, X_te_er, Y_te, seed=42, max_kernel_samples=1000)

        maha_clean = guard.distances(X_te)
        maha_leace = guard.distances(X_te_er)
        maha_splice = guard.distances(er_splice(X_te))

        hook_leace = make_hook(er_leace)
        hook_splice = make_hook(er_splice)

        m_leace_r1 = evaluate_dinowm_causal(
            model, p_hist_ev, prop_hist_ev, act_seq_ev, p_fut_ev, hook_leace, "t0",
            cem_idx, cand_acts, p_goal_cem, clean_costs, return_pooled_preds=True,
        )
        pooled_preds = m_leace_r1.pop("pooled_preds")
        sr_tr, sr_te = split_by_episode_id(win_ep_te, train_frac=0.5, seed=99)
        Y_win = win_concepts_te[cname]
        self_repair_r2 = {
            f"H{h+1}": fit_ridge_probe(pooled_preds[sr_tr, h], Y_win[sr_tr], pooled_preds[sr_te, h], Y_win[sr_te]).r2
            for h in (0, 1)
        }

        m_leace_r2 = evaluate_dinowm_causal(
            model, p_hist_ev, prop_hist_ev, act_seq_ev, p_fut_ev, hook_leace, "every_step",
            cem_idx, cand_acts, p_goal_cem, clean_costs,
        )
        m_splice_r1 = evaluate_dinowm_causal(
            model, p_hist_ev, prop_hist_ev, act_seq_ev, p_fut_ev, hook_splice, "t0",
            cem_idx, cand_acts, p_goal_cem, clean_costs,
        )

        # Matched nulls: 20 draws for primary Rand-PCA, 10 draws for cached Rand-Rank & Rand-Norm
        null_sets = sample_null_erasers(X_tr, er_leace, n_draws=20, seed=555)
        null_summary: Dict[str, Dict[str, List[float]]] = {}
        for null_name, er_list in null_sets.items():
            if null_name == "Rand-Rank" and er_leace.rank in rand_rank_cache:
                null_summary[null_name] = rand_rank_cache[er_leace.rank]
                continue
            eval_list = er_list if null_name == "Rand-PCA" else er_list[:10]
            rec: Dict[str, List[float]] = {
                "H1": [], "H2": [],
                "cem_flip_rate": [], "cem_spearman_rho": [], "cem_plan_regret": [],
            }
            for er_n in eval_list:
                mn = evaluate_dinowm_causal(
                    model, p_hist_ev, prop_hist_ev, act_seq_ev, p_fut_ev, make_hook(er_n), "t0",
                    cem_idx, cand_acts, p_goal_cem, clean_costs,
                )
                rec["H1"].append(mn["rollout_mse"]["H1"])
                rec["H2"].append(mn["rollout_mse"]["H2"])
                rec["cem_flip_rate"].append(mn["cem_flip_rate"])
                rec["cem_spearman_rho"].append(mn["cem_spearman_rho"])
                rec["cem_plan_regret"].append(mn["cem_plan_regret"])
            null_summary[null_name] = rec
            if null_name == "Rand-Rank":
                rand_rank_cache[er_leace.rank] = rec

        ces_by_null = {}
        for nkey in ("Rand-PCA", "Rand-Rank", "Rand-Norm"):
            ces_by_null[nkey] = {
                "rollout_H1": vars(compute_ces(clean_metrics["rollout_mse"]["H1"], m_leace_r1["rollout_mse"]["H1"], null_summary[nkey]["H1"], True)),
                "rollout_H2": vars(compute_ces(clean_metrics["rollout_mse"]["H2"], m_leace_r1["rollout_mse"]["H2"], null_summary[nkey]["H2"], True)),
                "cem_flip_rate": vars(compute_ces(0.0, m_leace_r1["cem_flip_rate"], null_summary[nkey]["cem_flip_rate"], True)),
                "cem_plan_regret": vars(compute_ces(0.0, m_leace_r1["cem_plan_regret"], null_summary[nkey]["cem_plan_regret"], True)),
            }

        ces_h2 = ces_by_null["Rand-PCA"]["rollout_H2"]
        quadrant = classify_quadrant(sel.selectivity, ces_h2["ces_z"], ces_h2["p_exceeds_null"])

        concept_results[cname] = {
            "dim": int(Y_tr.shape[1]),
            "decodability": {
                "r2_lin": sel.r2_real,
                "r2_ctrl_mean": sel.r2_control_mean,
                "selectivity": sel.selectivity,
                "post_leace_r2_lin": post_lin.r2,
                "post_leace_r2_mlp": post_nl.r2_mlp,
                "post_leace_r2_rbf": post_nl.r2_rbf,
                "post_leace_r2_quad": post_nl.r2_quad,
                "post_leace_r2_nl_max": post_nl.r2_max,
            },
            "eraser_diagnostics": {
                "leace_rank": er_leace.rank,
                "leace_method": er_leace.method,
                "leace_trace_ratio": er_leace.trace_ratio,
                "leace_distortion_mse": er_leace.distortion_mse(X_te),
                "rand_pca_distortion_mse": float(np.mean([e.distortion_mse(X_te) for e in null_sets["Rand-PCA"]])),
                "splice_trace_ratio": er_splice.trace_ratio,
                "maha_natural_p95": guard.natural_p95,
                "maha_clean_median": float(np.median(maha_clean)),
                "maha_leace_median": float(np.median(maha_leace)),
                "maha_leace_p95": float(np.percentile(maha_leace, 95)),
                "maha_splice_p95": float(np.percentile(maha_splice, 95)),
            },
            "leace_r1": m_leace_r1,
            "leace_r2": m_leace_r2,
            "splice_r1": m_splice_r1,
            "self_repair_r2": self_repair_r2,
            "null_means": {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in null_summary.items()},
            "null_stds": {k: {m: float(np.std(v, ddof=1)) for m, v in d.items()} for k, d in null_summary.items()},
            "ces_by_null": ces_by_null,
            "quadrant": quadrant,
        }
        print(
            f"  [DINO-WM PushT] {cname:14s} ({time.time()-tc0:.0f}s) | R2={sel.r2_real:.3f} S={sel.selectivity:.3f} "
            f"pLin={post_lin.r2:.3f} pNL={post_nl.r2_max:.3f} | "
            f"H2={m_leace_r1['rollout_mse']['H2']:.4f} (PCA={np.mean(null_summary['Rand-PCA']['H2']):.4f}, CES={ces_h2['ces_z']:+.2f}) | "
            f"Flip={m_leace_r1['cem_flip_rate']:.3f} (PCA={np.mean(null_summary['Rand-PCA']['cem_flip_rate']):.3f}) | "
            f"RepairH1={self_repair_r2['H1']:.3f} | {quadrant}"
        )

    cross_leace = cross_concept_preservation_matrix(X_tr, X_te, concepts_tr, concepts_te, leace_erasers)
    cross_splice = cross_concept_preservation_matrix(X_tr, X_te, concepts_tr, concepts_te, splice_erasers)

    out = {
        "model": "facebook/jepa-wms/dino_wm_pusht",
        "n_train": int(np.sum(tr_mask)),
        "n_test": int(np.sum(te_mask)),
        "n_test_windows": int(len(p_hist_ev)),
        "clean_metrics": clean_metrics,
        "concepts": concept_results,
        "cross_concept_leace": cross_leace,
        "cross_concept_splice": cross_splice,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open("results/dinowm/pusht.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/dinowm/pusht.json ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
