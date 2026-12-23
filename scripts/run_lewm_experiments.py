"""Family 2 (LeWM) complete concept erasure experiment suite on PushT.

Evaluates frozen official quentinll/lewm-pusht (ViT-Tiny + SIGReg projector
z_t in R^192 + 6-layer AdaLN-Zero causal Transformer predictor) on live
gym-pusht trajectories (strict 50/50 episode-ID split):
  - RQ1: Linear decodability, Hewitt-Liang selectivity, LEACE/SPLICE erasure,
         post-erasure nonlinear/quadratic probe audit, 50-draw matched nulls
         (Rand-Rank, Rand-PCA, Rand-Norm), CES & 4-quadrant taxonomy.
  - RQ2: Regime 1 (t0-only) vs Regime 2 (every-step) autoregressive rollout MSE
         (H=1,2,3), latent self-repair R^2(v_j | z_hat_{t+1}), and CEM goal-reaching
         action-ranking flip rate, Spearman rho, and planning regret.
  - RQ3: In-distribution counterfactual interchange patching.
  - RQ4: SPLICE vs LEACE collateral concept preservation & Mahalanobis guardrail.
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
    interchange_patch,
    sample_null_erasers,
)
from src.models.lewm import FrozenLeWM, LeWMEraserHook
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
    arr = np.stack(rgb_list, axis=0)  # (N, H, W, 3)
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def collect_pusht_trajectories(
    model: FrozenLeWM,
    n_episodes: int = 100,
    n_chunks: int = 10,
    frameskip: int = 5,
    seed: int = 42,
) -> Dict[str, object]:
    """Collect live gym-pusht trajectories with diverse pushing/rotation coverage."""
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    rng = np.random.default_rng(seed)

    all_z, all_cls, all_ep = [], [], []
    concepts_accum: Dict[str, List[np.ndarray]] = {
        "agent_pos": [],
        "block_pos": [],
        "block_angle": [],
        "agent_to_block": [],
        "agent_vel": [],
    }

    # Rollout windows: T0=3 history frames + H=3 future frames = 6 consecutive chunk frames
    win_z_hist, win_act_seq, win_z_fut, win_z_goal, win_ep = [], [], [], [], []
    win_concepts: Dict[str, List[np.ndarray]] = {k: [] for k in concepts_accum}

    t0 = time.time()
    for ep in range(n_episodes):
        obs, info = env.reset(seed=1000 + ep)
        ep_imgs = [env.render()]
        ep_acts_chunks = []
        ep_concepts = []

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

        ep_concepts.append(_extract(info))
        # Pick an episode-level waypoint/push mode so agent actually contacts and rotates the T-block
        for ch in range(n_chunks):
            chunk_targets = []
            # 60% push through the block, 40% explore workspace
            push_mode = rng.random() < 0.65
            bias = rng.normal(0.0, 45.0, size=2)
            for _ in range(frameskip):
                pos = info["pos_agent"].copy()
                blk = info["block_pose"][:2].copy()
                if push_mode:
                    vec = (blk + bias) - pos
                else:
                    vec = rng.uniform(-120.0, 120.0, size=2)
                norm = np.linalg.norm(vec) + 1e-6
                step_vec = vec / norm * min(norm, rng.uniform(25.0, 65.0))
                tgt = np.clip(pos + step_vec, 16.0, 496.0).astype(np.float32)
                obs, _, term, trunc, info = env.step(tgt)
                chunk_targets.append(tgt / 512.0)  # Verified normalized target action
            ep_acts_chunks.append(np.concatenate(chunk_targets, axis=0))  # (10,)
            ep_imgs.append(env.render())
            ep_concepts.append(_extract(info))

        # Batch-encode all (n_chunks + 1) frames of this episode
        img_t = prep_images(ep_imgs)
        z_ep, cls_ep = model.encode(img_t, return_cls=True)
        z_np = z_ep.numpy().astype(np.float64)
        cls_np = cls_ep.numpy().astype(np.float64)

        for i in range(len(ep_concepts)):
            all_z.append(z_np[i])
            all_cls.append(cls_np[i])
            all_ep.append(ep)
            for k in concepts_accum:
                concepts_accum[k].append(ep_concepts[i][k])

        # Build rollout windows: T0=3 history [t, t+1, t+2], H=3 future [t+3, t+4, t+5]
        acts_arr = np.stack(ep_acts_chunks, axis=0).astype(np.float32)  # (n_chunks, 10)
        z_goal = z_np[-1]
        for t in range(0, n_chunks - 5 + 1, 2):
            win_z_hist.append(z_np[t : t + 3])
            win_act_seq.append(acts_arr[t : t + 5])  # T0 + H - 1 = 5 actions
            win_z_fut.append(z_np[t + 3 : t + 6])
            win_z_goal.append(z_goal)
            win_ep.append(ep)
            for k in win_concepts:
                win_concepts[k].append(ep_concepts[t + 2][k])  # state at t0 = end of history

        if (ep + 1) % 25 == 0:
            print(f"  Collected {ep+1}/{n_episodes} PushT episodes ({time.time() - t0:.1f}s)")

    env.close()
    return {
        "z": np.asarray(all_z, dtype=np.float64),
        "cls": np.asarray(all_cls, dtype=np.float64),
        "ep_ids": np.asarray(all_ep, dtype=np.int64),
        "concepts": {k: np.asarray(v, dtype=np.float64) for k, v in concepts_accum.items()},
        "win_z_hist": np.asarray(win_z_hist, dtype=np.float32),
        "win_act_seq": np.asarray(win_act_seq, dtype=np.float32),
        "win_z_fut": np.asarray(win_z_fut, dtype=np.float32),
        "win_z_goal": np.asarray(win_z_goal, dtype=np.float32),
        "win_ep": np.asarray(win_ep, dtype=np.int64),
        "win_concepts": {k: np.asarray(v, dtype=np.float64) for k, v in win_concepts.items()},
    }


def make_hook(eraser: LinearEraser) -> LeWMEraserHook:
    return LeWMEraserHook(
        proj=torch.from_numpy(eraser.proj.astype(np.float32)),
        mean=torch.from_numpy(eraser.mean_x.astype(np.float32)),
    )


@torch.no_grad()
def evaluate_lewm_causal(
    model: FrozenLeWM,
    z_hist_ev: torch.Tensor,
    act_seq_ev: torch.Tensor,
    z_fut_ev: torch.Tensor,
    hook: LeWMEraserHook | None,
    regime: str,
    cem_idx: np.ndarray,
    cand_acts: torch.Tensor,  # (M, K_c, 5, 10)
    z_goal_cem: torch.Tensor,  # (M, 192)
    clean_costs: torch.Tensor,  # (M, K_c)
    return_rollout_latents: bool = False,
) -> Dict[str, object]:
    preds = model.rollout(z_hist_ev, act_seq_ev, hook=hook, regime=regime)  # (N, 3, 192)
    rollout_mse = {
        f"H{h+1}": float(F.mse_loss(preds[:, h, :], z_fut_ev[:, h, :]).item())
        for h in range(3)
    }

    # CEM goal-reaching action-ranking evaluation
    M, K_c, L, A = cand_acts.shape
    zh_m = z_hist_ev[cem_idx].unsqueeze(1).expand(M, K_c, -1, -1).reshape(M * K_c, 3, -1)
    a_flat = cand_acts.reshape(M * K_c, L, A)
    p_cem = model.rollout(zh_m, a_flat, hook=hook, regime=regime)[:, -1, :].reshape(M, K_c, -1)
    costs = torch.mean((p_cem - z_goal_cem.unsqueeze(1)) ** 2, dim=-1)  # (M, K_c), lower is better

    top1_clean = clean_costs.argmin(dim=1)
    top1_cur = costs.argmin(dim=1)
    flip_rate = float((top1_cur != top1_clean).float().mean().item())

    c_clean = clean_costs.numpy()
    c_cur = costs.numpy()
    rhos = []
    for i in range(M):
        r, _ = spearmanr(c_clean[i], c_cur[i])
        if np.isfinite(r):
            rhos.append(float(r))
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
    if return_rollout_latents:
        out["preds_np"] = preds.numpy().astype(np.float64)
    return out


@torch.no_grad()
def evaluate_lewm_interchange(
    model: FrozenLeWM,
    z_hist_te: np.ndarray,
    act_seq_te: np.ndarray,
    concept_te: np.ndarray,
    eraser: LinearEraser,
    n_pairs: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """Counterfactual interchange patching on LeWM predictor: swap donor concept into base history."""
    rng = np.random.default_rng(seed)
    n = len(z_hist_te)
    b_idx = rng.integers(0, n, size=n_pairs)
    d_idx = rng.integers(0, n, size=n_pairs)

    zb = z_hist_te[b_idx]  # (P, 3, 192)
    zd = z_hist_te[d_idx]
    zp = np.stack([interchange_patch(zb[:, t, :], zd[:, t, :], eraser) for t in range(3)], axis=1)

    act_b = torch.from_numpy(act_seq_te[b_idx, :3, :])
    pred_b = model.predict_next(torch.from_numpy(zb.astype(np.float32)), act_b)
    pred_d = model.predict_next(torch.from_numpy(zd.astype(np.float32)), act_b)
    pred_p = model.predict_next(torch.from_numpy(zp.astype(np.float32)), act_b)

    diff_bd = pred_d - pred_b
    diff_bp = pred_p - pred_b
    denom = torch.sum(diff_bd ** 2, dim=-1).clamp(min=1e-6)
    proj_frac = (torch.sum(diff_bp * diff_bd, dim=-1) / denom).clamp(-2.0, 2.0)

    dv = np.linalg.norm(concept_te[d_idx] - concept_te[b_idx], axis=-1)
    dz = torch.norm(diff_bp, dim=-1).numpy()
    corr = float(spearmanr(dv, dz).statistic) if np.std(dv) > 1e-8 and np.std(dz) > 1e-8 else 0.0

    return {
        "pred_shift_toward_donor_frac": float(proj_frac.mean().item()),
        "pred_shift_l2": float(np.mean(dz)),
        "concept_delta_vs_pred_delta_spearman": corr,
    }


def main() -> None:
    os.makedirs("results/lewm", exist_ok=True)
    t_start = time.time()
    model = FrozenLeWM("data/checkpoints/lewm/pusht")

    data = collect_pusht_trajectories(model, n_episodes=100, n_chunks=10, frameskip=5, seed=42)
    ep_ids = data["ep_ids"]
    tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)

    X_tr, X_te = data["z"][tr_mask], data["z"][te_mask]
    cls_tr, cls_te = data["cls"][tr_mask], data["cls"][te_mask]
    ep_tr, ep_te = ep_ids[tr_mask], ep_ids[te_mask]
    concepts_tr = {k: v[tr_mask] for k, v in data["concepts"].items()}
    concepts_te = {k: v[te_mask] for k, v in data["concepts"].items()}

    # Test rollout windows (only from test episodes!)
    test_ep_set = set(np.unique(ep_te).tolist())
    win_te_mask = np.isin(data["win_ep"], list(test_ep_set))
    z_hist_te = data["win_z_hist"][win_te_mask]
    act_seq_te = data["win_act_seq"][win_te_mask]
    z_fut_te = data["win_z_fut"][win_te_mask]
    z_goal_te = data["win_z_goal"][win_te_mask]
    win_ep_te = data["win_ep"][win_te_mask]
    win_concepts_te = {k: v[win_te_mask] for k, v in data["win_concepts"].items()}

    z_hist_ev = torch.from_numpy(z_hist_te)
    act_seq_ev = torch.from_numpy(act_seq_te)
    z_fut_ev = torch.from_numpy(z_fut_te)

    # Fixed 48 test states x 24 candidate action sequences for CEM ranking
    rng = np.random.default_rng(77)
    M = min(48, len(z_hist_te))
    K_c = 24
    cem_idx = rng.choice(len(z_hist_te), size=M, replace=False)
    base_acts = act_seq_ev[cem_idx]  # (M, 5, 10)
    noise = torch.from_numpy(rng.normal(0.0, 0.15, size=(M, K_c, 5, 10)).astype(np.float32))
    cand_acts = (base_acts.unsqueeze(1) + noise).clamp(0.0, 1.0)
    cand_acts[:, 0, :, :] = base_acts  # candidate 0 is ground-truth trajectory action
    z_goal_cem = torch.from_numpy(z_goal_te[cem_idx])

    with torch.no_grad():
        zh_m = z_hist_ev[cem_idx].unsqueeze(1).expand(M, K_c, -1, -1).reshape(M * K_c, 3, -1)
        p_clean = model.rollout(zh_m, cand_acts.reshape(M * K_c, 5, 10))[:, -1, :].reshape(M, K_c, -1)
        clean_costs = torch.mean((p_clean - z_goal_cem.unsqueeze(1)) ** 2, dim=-1)

    clean_metrics = evaluate_lewm_causal(
        model, z_hist_ev, act_seq_ev, z_fut_ev, None, "none",
        cem_idx, cand_acts, z_goal_cem, clean_costs,
    )
    print("Clean LeWM PushT rollout:", clean_metrics["rollout_mse"])

    guard = MahalanobisGuard.fit(X_tr)
    concept_names = list(concepts_tr.keys())
    leace_erasers: Dict[str, LinearEraser] = {}
    splice_erasers: Dict[str, LinearEraser] = {}
    concept_results: Dict[str, object] = {}

    for cname in concept_names:
        Y_tr, Y_te = concepts_tr[cname], concepts_te[cname]
        sel = hewitt_liang_selectivity(X_tr, Y_tr, X_te, Y_te, ep_tr, ep_te, n_draws=10, seed=42)
        cls_lin = fit_ridge_probe(cls_tr, Y_tr, cls_te, Y_te)

        er_leace = fit_leace(X_tr, Y_tr, constrain_cov_trace=True)
        leace_erasers[cname] = er_leace

        # For SPLICE, preserve the other primary independent physical variables (avoid collinear agent_to_block)
        base_others = [k for k in ("agent_pos", "block_pos", "block_angle", "agent_vel") if k != cname]
        if cname == "agent_to_block":
            base_others = ["block_angle", "agent_vel"]
        Y_pres_tr = np.concatenate([concepts_tr[k] for k in base_others], axis=1)
        er_splice = fit_splice(X_tr, Y_tr, Y_pres_tr, constrain_cov_trace=True)
        splice_erasers[cname] = er_splice

        X_tr_er, X_te_er = er_leace(X_tr), er_leace(X_te)
        post_lin = fit_ridge_probe(X_tr_er, Y_tr, X_te_er, Y_te)
        post_nl = fit_nonlinear_probes(X_tr_er, Y_tr, X_te_er, Y_te, seed=42, max_kernel_samples=1200)

        maha_clean = guard.distances(X_te)
        maha_leace = guard.distances(X_te_er)
        maha_splice = guard.distances(er_splice(X_te))

        hook_leace = make_hook(er_leace)
        hook_splice = make_hook(er_splice)

        m_leace_r1 = evaluate_lewm_causal(
            model, z_hist_ev, act_seq_ev, z_fut_ev, hook_leace, "t0",
            cem_idx, cand_acts, z_goal_cem, clean_costs, return_rollout_latents=True,
        )
        preds_np = m_leace_r1.pop("preds_np")
        sr_tr, sr_te = split_by_episode_id(win_ep_te, train_frac=0.5, seed=99)
        Y_win = win_concepts_te[cname]
        self_repair_r2 = {
            f"H{h+1}": fit_ridge_probe(preds_np[sr_tr, h], Y_win[sr_tr], preds_np[sr_te, h], Y_win[sr_te]).r2
            for h in (0, 2)
        }

        m_leace_r2 = evaluate_lewm_causal(
            model, z_hist_ev, act_seq_ev, z_fut_ev, hook_leace, "every_step",
            cem_idx, cand_acts, z_goal_cem, clean_costs,
        )
        m_splice_r1 = evaluate_lewm_causal(
            model, z_hist_ev, act_seq_ev, z_fut_ev, hook_splice, "t0",
            cem_idx, cand_acts, z_goal_cem, clean_costs,
        )
        m_splice_r2 = evaluate_lewm_causal(
            model, z_hist_ev, act_seq_ev, z_fut_ev, hook_splice, "every_step",
            cem_idx, cand_acts, z_goal_cem, clean_costs,
        )

        # 50-draw matched nulls (Rand-Rank, Rand-PCA, Rand-Norm)
        null_sets = sample_null_erasers(X_tr, er_leace, n_draws=50, seed=777)
        null_summary: Dict[str, Dict[str, List[float]]] = {}
        for null_name, er_list in null_sets.items():
            rec: Dict[str, List[float]] = {
                "H1": [], "H2": [], "H3": [],
                "cem_flip_rate": [], "cem_spearman_rho": [], "cem_plan_regret": [],
            }
            for er_n in er_list:
                mn = evaluate_lewm_causal(
                    model, z_hist_ev, act_seq_ev, z_fut_ev, make_hook(er_n), "t0",
                    cem_idx, cand_acts, z_goal_cem, clean_costs,
                )
                for hk in ("H1", "H2", "H3"):
                    rec[hk].append(mn["rollout_mse"][hk])
                rec["cem_flip_rate"].append(mn["cem_flip_rate"])
                rec["cem_spearman_rho"].append(mn["cem_spearman_rho"])
                rec["cem_plan_regret"].append(mn["cem_plan_regret"])
            null_summary[null_name] = rec

        ces_by_null = {}
        for nkey in ("Rand-PCA", "Rand-Rank", "Rand-Norm"):
            ces_by_null[nkey] = {
                "rollout_H1": vars(compute_ces(clean_metrics["rollout_mse"]["H1"], m_leace_r1["rollout_mse"]["H1"], null_summary[nkey]["H1"], True)),
                "rollout_H3": vars(compute_ces(clean_metrics["rollout_mse"]["H3"], m_leace_r1["rollout_mse"]["H3"], null_summary[nkey]["H3"], True)),
                "cem_flip_rate": vars(compute_ces(0.0, m_leace_r1["cem_flip_rate"], null_summary[nkey]["cem_flip_rate"], True)),
                "cem_plan_regret": vars(compute_ces(0.0, m_leace_r1["cem_plan_regret"], null_summary[nkey]["cem_plan_regret"], True)),
            }

        patch_res = evaluate_lewm_interchange(model, z_hist_te, act_seq_te, Y_win, er_leace, n_pairs=200, seed=42)
        ces_h3 = ces_by_null["Rand-PCA"]["rollout_H3"]
        quadrant = classify_quadrant(sel.selectivity, ces_h3["ces_z"], ces_h3["p_exceeds_null"])

        concept_results[cname] = {
            "dim": int(Y_tr.shape[1]),
            "decodability": {
                "r2_lin": sel.r2_real,
                "r2_cls_lin": cls_lin.r2,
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
            "splice_r2": m_splice_r2,
            "self_repair_r2": self_repair_r2,
            "null_means": {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in null_summary.items()},
            "null_stds": {k: {m: float(np.std(v, ddof=1)) for m, v in d.items()} for k, d in null_summary.items()},
            "ces_by_null": ces_by_null,
            "interchange_patching": patch_res,
            "quadrant": quadrant,
        }
        print(
            f"  [LeWM PushT] {cname:14s} | R2={sel.r2_real:.3f} S={sel.selectivity:.3f} "
            f"pLin={post_lin.r2:.3f} pNL={post_nl.r2_max:.3f} | "
            f"H3={m_leace_r1['rollout_mse']['H3']:.4f} (PCA={np.mean(null_summary['Rand-PCA']['H3']):.4f}, CES={ces_h3['ces_z']:+.2f}) | "
            f"Flip={m_leace_r1['cem_flip_rate']:.3f} (PCA={np.mean(null_summary['Rand-PCA']['cem_flip_rate']):.3f}) | "
            f"RepairH1={self_repair_r2['H1']:.3f} | {quadrant}"
        )

    cross_leace = cross_concept_preservation_matrix(X_tr, X_te, concepts_tr, concepts_te, leace_erasers)
    cross_splice = cross_concept_preservation_matrix(X_tr, X_te, concepts_tr, concepts_te, splice_erasers)

    out = {
        "model": "quentinll/lewm-pusht",
        "n_train": int(np.sum(tr_mask)),
        "n_test": int(np.sum(te_mask)),
        "n_test_windows": int(len(z_hist_te)),
        "clean_metrics": clean_metrics,
        "concepts": concept_results,
        "cross_concept_leace": cross_leace,
        "cross_concept_splice": cross_splice,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open("results/lewm/pusht.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/lewm/pusht.json ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
