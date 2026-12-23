"""Family 1 (TD-MPC2) complete concept erasure experiment suite.

Evaluates frozen official nicklashansen/tdmpc2 5M DMControl checkpoints across
3 tasks (pendulum-swingup, reacher-easy, cheetah-run) x 3 seeds (9 checkpoints)
in both pre-SimNorm and post-SimNorm latent spaces:
  - RQ1: Linear decodability, Hewitt-Liang selectivity, LEACE/SPLICE erasure,
         post-erasure nonlinear/quadratic probe audit, 50-draw matched nulls
         (Rand-Rank, Rand-Norm, Rand-PCA), CES & 4-quadrant taxonomy.
  - RQ2: Regime 1 (t0-only) vs Regime 2 (every-step) dynamics rollout error,
         latent self-repair R^2(v_j | z_hat_{t+k}), reward/Q shift, MPPI
         action-ranking flip rate & Spearman rho, and closed-loop return.
  - RQ3: In-distribution counterfactual interchange patching.
  - RQ4: SPLICE vs LEACE collateral concept preservation & Mahalanobis guardrail.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from dm_control import suite
from scipy.stats import spearmanr

from src.erasure import (
    LinearEraser,
    MahalanobisGuard,
    fit_leace,
    fit_splice,
    interchange_patch,
    sample_null_erasers,
)
from src.models.tdmpc2 import FrozenTDMPC2, TDMPCEraserHook
from src.probing import (
    cross_concept_preservation_matrix,
    fit_nonlinear_probes,
    fit_ridge_probe,
    hewitt_liang_selectivity,
    split_by_episode_id,
)
from src.stats import bootstrap_iqm_ci, classify_quadrant, compute_ces


def extract_concepts(dom: str, env, ts) -> Dict[str, np.ndarray]:
    """Extract ground-truth continuous physical state variables from MuJoCo physics."""
    qpos = env.physics.data.qpos.copy()
    qvel = env.physics.data.qvel.copy()
    obs = ts.observation
    if dom == "pendulum":
        return {
            "pole_angle": np.asarray(obs["orientation"], dtype=np.float64).ravel(),  # (2,) cos, sin
            "ang_vel": np.asarray([qvel[0]], dtype=np.float64),  # (1,)
        }
    if dom == "reacher":
        return {
            "joint_pos": np.asarray(qpos[:2], dtype=np.float64),  # (2,) shoulder, wrist
            "to_target": np.asarray(obs["to_target"], dtype=np.float64).ravel(),  # (2,)
            "joint_vel": np.asarray(qvel[:2], dtype=np.float64),  # (2,)
        }
    if dom == "cheetah":
        return {
            "torso_height": np.asarray([qpos[1]], dtype=np.float64),  # rootz
            "torso_pitch": np.asarray([qpos[2]], dtype=np.float64),  # rooty
            "forward_vel": np.asarray([qvel[0]], dtype=np.float64),  # rootx vel (reward-critical!)
            "torso_ang_vel": np.asarray([qvel[2]], dtype=np.float64),  # rooty vel
            "back_leg_pos": np.asarray(qpos[3:6], dtype=np.float64),  # bthigh, bshin, bfoot
            "front_leg_pos": np.asarray(qpos[6:9], dtype=np.float64),  # fthigh, fshin, ffoot
            "joint_vel": np.asarray(qvel[3:9], dtype=np.float64),  # 6 joint vels
        }
    raise ValueError(f"Unsupported domain: {dom}")


def flatten_obs(ts) -> np.ndarray:
    return np.concatenate([np.atleast_1d(v).ravel() for v in ts.observation.values()]).astype(np.float32)


def collect_trajectories(
    dom: str,
    task: str,
    model: FrozenTDMPC2,
    n_episodes: int = 80,
    horizon_collect: int = 5,
    stride: int = 5,
    seed: int = 0,
) -> Dict[str, object]:
    """Collect held-out trajectory dataset with H-step future sequences and MuJoCo physics.

    Uses 50% clean policy rollouts + 50% noisy exploration rollouts (sigma=0.20)
    so the physical state space has full dynamical coverage.
    """
    rng = np.random.default_rng(seed)
    obs_list, act_seq_list, fut_obs_list, rew_list = [], [], [], []
    z_post_list, h_pre_list, ep_ids = [], [], []
    concepts_accum: Dict[str, List[np.ndarray]] = {}

    for ep in range(n_episodes):
        env = suite.load(dom, task, task_kwargs={"random": 1000 * seed + ep})
        ts = env.reset()
        noisy = ep % 2 == 1

        ep_obs, ep_acts, ep_rews, ep_concepts = [], [], [], []
        while not ts.last():
            o = flatten_obs(ts)
            c = extract_concepts(dom, env, ts)
            with torch.no_grad():
                z = model.encode(torch.from_numpy(o).unsqueeze(0))
                a = model.act_pi(z, deterministic=True).squeeze(0).numpy()
            if noisy:
                a = np.clip(a + rng.normal(0.0, 0.20, size=a.shape), -1.0, 1.0).astype(np.float32)
            ep_obs.append(o)
            ep_acts.append(a)
            ep_concepts.append(c)

            r_sum = 0.0
            for _ in range(2):  # action_repeat = 2
                ts = env.step(a)
                r_sum += float(ts.reward or 0.0)
                if ts.last():
                    break
            ep_rews.append(r_sum)

        T = len(ep_obs)
        # Sample windows of length horizon_collect + 1
        for t in range(0, T - horizon_collect - 1, stride):
            obs_list.append(ep_obs[t])
            act_seq_list.append(np.stack(ep_acts[t : t + horizon_collect], axis=0))
            fut_obs_list.append(np.stack(ep_obs[t + 1 : t + 1 + horizon_collect], axis=0))
            rew_list.append(ep_rews[t])
            ep_ids.append(ep)
            for k, v in ep_concepts[t].items():
                concepts_accum.setdefault(k, []).append(v)

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    act_seq_arr = np.asarray(act_seq_list, dtype=np.float32)  # (N, H, A)
    fut_obs_arr = np.asarray(fut_obs_list, dtype=np.float32)  # (N, H, obs_dim)
    rew_arr = np.asarray(rew_list, dtype=np.float32)
    ep_ids_arr = np.asarray(ep_ids, dtype=np.int64)
    concepts = {k: np.asarray(v, dtype=np.float64) for k, v in concepts_accum.items()}

    # Batch-encode all obs and future obs
    with torch.no_grad():
        z_post, h_pre = model.encode(torch.from_numpy(obs_arr), return_pre=True)
        N, H, O = fut_obs_arr.shape
        z_fut = model.encode(torch.from_numpy(fut_obs_arr.reshape(N * H, O))).reshape(N, H, -1)

    return {
        "obs": obs_arr,
        "act_seq": act_seq_arr,
        "fut_obs": fut_obs_arr,
        "rew": rew_arr,
        "ep_ids": ep_ids_arr,
        "z_post": z_post.numpy().astype(np.float64),
        "h_pre": h_pre.numpy().astype(np.float64),
        "z_fut": z_fut.numpy().astype(np.float64),
        "concepts": concepts,
    }


def make_hook(eraser: LinearEraser, space: str) -> TDMPCEraserHook:
    return TDMPCEraserHook(
        proj=torch.from_numpy(eraser.proj.astype(np.float32)),
        mean=torch.from_numpy(eraser.mean_x.astype(np.float32)),
        space=space,
    )


@torch.no_grad()
def evaluate_causal_metrics(
    model: FrozenTDMPC2,
    obs_test: np.ndarray,
    act_seq_test: np.ndarray,
    z_fut_test: np.ndarray,
    hook: TDMPCEraserHook | None,
    regime: str,
    mppi_indices: np.ndarray,
    cand_actions: torch.Tensor,
    clean_vals: torch.Tensor,
    clean_rew: torch.Tensor,
    clean_q: torch.Tensor,
    clean_pi: torch.Tensor,
    return_rollout_latents: bool = False,
) -> Dict[str, object]:
    """Compute rollout MSE (H=1,3,5), reward/Q/pi shifts, and MPPI action-ranking flip rate."""
    init_hook = hook if regime in ("t0", "every_step") else None
    step_hook = hook if regime == "every_step" else None

    obs_t = torch.from_numpy(obs_test)
    act_t = torch.from_numpy(act_seq_test)  # (N, H, A)
    z_fut_t = torch.from_numpy(z_fut_test.astype(np.float32))  # (N, H, D)
    H = act_t.shape[1]

    z0 = model.encode(obs_t, hook=init_hook)
    a0 = act_t[:, 0, :]

    rew_pred = model.predict_reward(z0, a0)
    q_pred = model.predict_q(z0, a0)
    pi_pred = model.act_pi(z0, deterministic=True)

    rew_mse = float(torch.mean((rew_pred - clean_rew) ** 2).item())
    q_mse = float(torch.mean((q_pred - clean_q) ** 2).item())
    pi_l2 = float(torch.mean(torch.norm(pi_pred - clean_pi, dim=-1)).item())

    # Multi-step dynamics rollout
    z = z0
    rollout_mse = {}
    z_steps = []
    for k in range(H):
        z = model.step_dynamics(z, act_t[:, k, :], hook=step_hook)
        if return_rollout_latents:
            z_steps.append(z.numpy().astype(np.float64))
        if (k + 1) in (1, 3, 5):
            rollout_mse[f"H{k+1}"] = float(torch.mean((z - z_fut_t[:, k, :]) ** 2).item())

    # MPPI action-ranking evaluation on mppi_indices (fixed 64 candidate action sequences per state)
    # cand_actions: (M, H_mppi, K_cand, A)
    M, H_m, K_c, A = cand_actions.shape
    z_m = z0[mppi_indices]  # (M, D)
    # Flatten (M*K_c, D) and (H_m, M*K_c, A)
    z_flat = z_m.unsqueeze(1).expand(M, K_c, -1).reshape(M * K_c, -1)
    a_flat = cand_actions.permute(1, 0, 2, 3).reshape(H_m, M * K_c, A)
    vals_flat = model.score_action_sequences(z_flat, a_flat, step_hook=step_hook)
    vals = vals_flat.reshape(M, K_c)

    top1_clean = clean_vals.argmax(dim=1)
    top1_cur = vals.argmax(dim=1)
    flip_rate = float((top1_cur != top1_clean).float().mean().item())

    # Mean Spearman rank correlation across states
    v_c = clean_vals.numpy()
    v_e = vals.numpy()
    rhos = []
    for i in range(M):
        r, _ = spearmanr(v_c[i], v_e[i])
        if np.isfinite(r):
            rhos.append(float(r))
    mean_rho = float(np.mean(rhos)) if rhos else 0.0

    # Value-weighted top-1 regret: clean value of clean-best minus clean value of erased-best
    best_clean_v = clean_vals.gather(1, top1_clean.unsqueeze(1)).squeeze(1)
    chosen_clean_v = clean_vals.gather(1, top1_cur.unsqueeze(1)).squeeze(1)
    plan_regret = float(torch.mean(best_clean_v - chosen_clean_v).item())

    out: Dict[str, object] = {
        "rollout_mse": rollout_mse,
        "rew_shift_mse": rew_mse,
        "q_shift_mse": q_mse,
        "pi_shift_l2": pi_l2,
        "mppi_flip_rate": flip_rate,
        "mppi_spearman_rho": mean_rho,
        "mppi_plan_regret": plan_regret,
    }
    if return_rollout_latents:
        out["z_steps"] = z_steps
    return out


def eval_closed_loop_pi(
    dom: str,
    task: str,
    model: FrozenTDMPC2,
    hook: TDMPCEraserHook | None,
    n_episodes: int = 20,
    seed_offset: int = 5000,
) -> List[float]:
    """Evaluate closed-loop DMControl return under frozen encoder + policy prior."""
    rets = []
    for ep in range(n_episodes):
        env = suite.load(dom, task, task_kwargs={"random": seed_offset + ep})
        ts = env.reset()
        ep_ret = 0.0
        while not ts.last():
            obs = torch.from_numpy(flatten_obs(ts)).unsqueeze(0)
            z = model.encode(obs, hook=hook)
            act = model.act_pi(z, deterministic=True).squeeze(0).numpy()
            for _ in range(2):
                ts = env.step(act)
                ep_ret += float(ts.reward or 0.0)
                if ts.last():
                    break
        rets.append(ep_ret)
    return rets


def eval_closed_loop_mppi(
    dom: str,
    task: str,
    model: FrozenTDMPC2,
    hook: TDMPCEraserHook | None,
    regime: str,
    n_episodes: int = 5,
    seed_offset: int = 8000,
) -> List[float]:
    """Evaluate closed-loop DMControl return under full MPPI world-model planning."""
    rets = []
    for ep in range(n_episodes):
        env = suite.load(dom, task, task_kwargs={"random": seed_offset + ep})
        ts = env.reset()
        ep_ret = 0.0
        prev_mean = None
        gen = torch.Generator().manual_seed(ep)
        while not ts.last():
            obs = torch.from_numpy(flatten_obs(ts))
            act, prev_mean = model.plan_mppi(
                obs,
                hook=hook,
                regime=regime,
                horizon=3,
                num_samples=96,
                num_pi_trajs=12,
                iterations=4,
                num_elites=20,
                prev_mean=prev_mean,
                generator=gen,
            )
            act_np = act.numpy()
            for _ in range(2):
                ts = env.step(act_np)
                ep_ret += float(ts.reward or 0.0)
                if ts.last():
                    break
        rets.append(ep_ret)
    return rets


@torch.no_grad()
def evaluate_interchange_patching(
    model: FrozenTDMPC2,
    z_test: np.ndarray,
    concept_test: np.ndarray,
    eraser: LinearEraser,
    space: str,
    n_pairs: int = 400,
    seed: int = 42,
) -> Dict[str, float]:
    """In-distribution counterfactual interchange patching (Geiger et al. 2021).

    For pairs (base, donor), swaps ONLY the erased concept subspace from donor
    into base while keeping the orthogonal complement fixed, then checks whether
    the model's policy action & Q-value move toward the donor's action/Q-value.
    """
    rng = np.random.default_rng(seed)
    n = len(z_test)
    base_idx = rng.integers(0, n, size=n_pairs)
    donor_idx = rng.integers(0, n, size=n_pairs)

    z_base = z_test[base_idx]
    z_donor = z_test[donor_idx]
    z_patched = interchange_patch(z_base, z_donor, eraser)

    def _to_post(x_np: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(x_np.astype(np.float32))
        if space == "pre_simnorm":
            from src.models.tdmpc2 import simnorm
            return simnorm(t, model.simnorm_dim)
        return t

    zb_t, zd_t, zp_t = _to_post(z_base), _to_post(z_donor), _to_post(z_patched)
    pi_b = model.act_pi(zb_t, deterministic=True)
    pi_d = model.act_pi(zd_t, deterministic=True)
    pi_p = model.act_pi(zp_t, deterministic=True)

    # Fractional shift along the (pi_d - pi_b) direction
    diff_bd = pi_d - pi_b
    diff_bp = pi_p - pi_b
    denom = torch.sum(diff_bd ** 2, dim=-1).clamp(min=1e-6)
    proj_frac = (torch.sum(diff_bp * diff_bd, dim=-1) / denom).clamp(-2.0, 2.0)

    # Correlation between ||v_donor - v_base|| and ||pi_patched - pi_base||
    dv = np.linalg.norm(concept_test[donor_idx] - concept_test[base_idx], axis=-1)
    dpi = torch.norm(diff_bp, dim=-1).numpy()
    corr = float(spearmanr(dv, dpi).statistic) if np.std(dv) > 1e-8 and np.std(dpi) > 1e-8 else 0.0

    # Q-value shift toward donor Q(z, pi(z))
    qb = model.predict_q(zb_t, pi_b)
    qd = model.predict_q(zd_t, pi_d)
    qp = model.predict_q(zp_t, pi_p)
    q_corr = float(spearmanr((qd - qb).numpy(), (qp - qb).numpy()).statistic)
    if not np.isfinite(q_corr):
        q_corr = 0.0

    return {
        "pi_shift_toward_donor_frac": float(proj_frac.mean().item()),
        "pi_shift_l2": float(np.mean(dpi)),
        "concept_delta_vs_pi_delta_spearman": corr,
        "q_shift_toward_donor_spearman": q_corr,
    }


def run_single_checkpoint(
    dom: str,
    task: str,
    seed_id: int,
    space: str = "post_simnorm",
    n_null: int = 50,
    n_episodes: int = 80,
    run_mppi_closed_loop: bool = True,
) -> Dict[str, object]:
    t_start = time.time()
    ckpt_path = f"data/checkpoints/tdmpc2/dmcontrol/{dom}-{task}-{seed_id}.pt"
    model = FrozenTDMPC2(ckpt_path)

    data = collect_trajectories(dom, task, model, n_episodes=n_episodes, horizon_collect=5, stride=5, seed=seed_id)
    ep_ids = data["ep_ids"]
    tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)

    lat_key = "h_pre" if space == "pre_simnorm" else "z_post"
    X_tr = data[lat_key][tr_mask]
    X_te = data[lat_key][te_mask]
    ep_tr = ep_ids[tr_mask]
    ep_te = ep_ids[te_mask]

    obs_te = data["obs"][te_mask]
    act_seq_te = data["act_seq"][te_mask]
    z_fut_te = data["z_fut"][te_mask]

    concepts_tr = {k: v[tr_mask] for k, v in data["concepts"].items()}
    concepts_te = {k: v[te_mask] for k, v in data["concepts"].items()}

    # Subsample 500 held-out test transitions for fast exact dynamics/null sweeps
    rng = np.random.default_rng(100 + seed_id)
    n_test_full = len(obs_te)
    eval_idx = rng.choice(n_test_full, size=min(500, n_test_full), replace=False)
    eval_idx.sort()
    obs_ev = obs_te[eval_idx]
    act_seq_ev = act_seq_te[eval_idx]
    z_fut_ev = z_fut_te[eval_idx]
    ep_ev = ep_te[eval_idx]

    mppi_indices = rng.choice(len(obs_ev), size=min(64, len(obs_ev)), replace=False)
    M = len(mppi_indices)
    K_c = 32
    H_m = 3
    gen = torch.Generator().manual_seed(200 + seed_id)

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_ev)
        act_t = torch.from_numpy(act_seq_ev)
        z0_clean = model.encode(obs_t)
        clean_rew = model.predict_reward(z0_clean, act_t[:, 0, :])
        clean_q = model.predict_q(z0_clean, act_t[:, 0, :])
        clean_pi = model.act_pi(z0_clean, deterministic=True)

        # Candidate action sequences around clean policy prior + Gaussian perturbations
        z_m = z0_clean[mppi_indices]
        pi_m = model.act_pi(z_m, deterministic=True)
        noise = torch.randn((M, H_m, K_c, model.action_dim), generator=gen) * 0.6
        cand_actions = (pi_m[:, None, None, :] + noise).clamp(-1.0, 1.0)
        cand_actions[:, 0, 0, :] = pi_m

        z_flat = z_m.unsqueeze(1).expand(M, K_c, -1).reshape(M * K_c, -1)
        a_flat = cand_actions.permute(1, 0, 2, 3).reshape(H_m, M * K_c, model.action_dim)
        clean_vals = model.score_action_sequences(z_flat, a_flat).reshape(M, K_c)

    clean_metrics = evaluate_causal_metrics(
        model, obs_ev, act_seq_ev, z_fut_ev, None, "none",
        mppi_indices, cand_actions, clean_vals, clean_rew, clean_q, clean_pi,
    )
    clean_pi_returns = eval_closed_loop_pi(dom, task, model, None, n_episodes=20, seed_offset=5000 + 100 * seed_id)
    clean_mppi_returns = (
        eval_closed_loop_mppi(dom, task, model, None, "none", n_episodes=5, seed_offset=8000 + 100 * seed_id)
        if run_mppi_closed_loop else []
    )

    guard = MahalanobisGuard.fit(X_tr)

    concept_names = list(concepts_tr.keys())
    leace_erasers: Dict[str, LinearEraser] = {}
    splice_erasers: Dict[str, LinearEraser] = {}
    concept_results: Dict[str, object] = {}

    for cname in concept_names:
        Y_tr = concepts_tr[cname]
        Y_te = concepts_te[cname]
        Y_ev = Y_te[eval_idx]

        # 1. Decodability & Hewitt-Liang selectivity
        sel = hewitt_liang_selectivity(X_tr, Y_tr, X_te, Y_te, ep_tr, ep_te, n_draws=10, seed=42)

        # 2. Fit LEACE (trace-constrained) & SPLICE (preserving all other concepts)
        er_leace = fit_leace(X_tr, Y_tr, constrain_cov_trace=True)
        leace_erasers[cname] = er_leace

        other_names = [k for k in concept_names if k != cname]
        if other_names:
            Y_preserve_tr = np.concatenate([concepts_tr[k] for k in other_names], axis=1)
            er_splice = fit_splice(X_tr, Y_tr, Y_preserve_tr, constrain_cov_trace=True)
        else:
            er_splice = er_leace
        splice_erasers[cname] = er_splice

        # 3. Post-erasure linear & nonlinear probe audit on LEACE
        X_tr_er = er_leace(X_tr)
        X_te_er = er_leace(X_te)
        post_lin = fit_ridge_probe(X_tr_er, Y_tr, X_te_er, Y_te)
        post_nl = fit_nonlinear_probes(X_tr_er, Y_tr, X_te_er, Y_te, seed=42, max_kernel_samples=1200)

        # 4. Mahalanobis manifold check
        maha_clean = guard.distances(X_te)
        maha_leace = guard.distances(X_te_er)
        maha_splice = guard.distances(er_splice(X_te))

        # 5. Causal metrics: LEACE Regime 1 (t0) & Regime 2 (every_step) + SPLICE (t0 & every_step)
        hook_leace = make_hook(er_leace, space)
        hook_splice = make_hook(er_splice, space)

        m_leace_r1 = evaluate_causal_metrics(
            model, obs_ev, act_seq_ev, z_fut_ev, hook_leace, "t0",
            mppi_indices, cand_actions, clean_vals, clean_rew, clean_q, clean_pi,
            return_rollout_latents=True,
        )
        # Self-repair audit: probe erased concept v_j from Regime-1 rolled-out latents z_hat_{t+1}, z_hat_{t+3}
        z_steps_r1 = m_leace_r1.pop("z_steps")
        sr_tr, sr_te = split_by_episode_id(ep_ev, train_frac=0.5, seed=99)
        self_repair_r2 = {}
        for step_idx in (0, 2):  # H=1 and H=3
            z_s = z_steps_r1[step_idx]
            sr_res = fit_ridge_probe(z_s[sr_tr], Y_ev[sr_tr], z_s[sr_te], Y_ev[sr_te])
            self_repair_r2[f"H{step_idx+1}"] = sr_res.r2

        m_leace_r2 = evaluate_causal_metrics(
            model, obs_ev, act_seq_ev, z_fut_ev, hook_leace, "every_step",
            mppi_indices, cand_actions, clean_vals, clean_rew, clean_q, clean_pi,
        )
        m_splice_r1 = evaluate_causal_metrics(
            model, obs_ev, act_seq_ev, z_fut_ev, hook_splice, "t0",
            mppi_indices, cand_actions, clean_vals, clean_rew, clean_q, clean_pi,
        )
        m_splice_r2 = evaluate_causal_metrics(
            model, obs_ev, act_seq_ev, z_fut_ev, hook_splice, "every_step",
            mppi_indices, cand_actions, clean_vals, clean_rew, clean_q, clean_pi,
        )

        # 6. 50-draw Matched Nulls (Rand-Rank, Rand-PCA, Rand-Norm) under Regime 1
        null_sets = sample_null_erasers(X_tr, er_leace, n_draws=n_null, seed=1000 + seed_id)
        null_summary: Dict[str, Dict[str, List[float]]] = {}
        for null_name, er_list in null_sets.items():
            rec: Dict[str, List[float]] = {
                "H1": [], "H3": [], "H5": [],
                "rew_shift_mse": [], "q_shift_mse": [], "pi_shift_l2": [],
                "mppi_flip_rate": [], "mppi_spearman_rho": [], "mppi_plan_regret": [],
            }
            for er_n in er_list:
                hn = make_hook(er_n, space)
                mn = evaluate_causal_metrics(
                    model, obs_ev, act_seq_ev, z_fut_ev, hn, "t0",
                    mppi_indices, cand_actions, clean_vals, clean_rew, clean_q, clean_pi,
                )
                rec["H1"].append(mn["rollout_mse"]["H1"])
                rec["H3"].append(mn["rollout_mse"]["H3"])
                rec["H5"].append(mn["rollout_mse"]["H5"])
                rec["rew_shift_mse"].append(mn["rew_shift_mse"])
                rec["q_shift_mse"].append(mn["q_shift_mse"])
                rec["pi_shift_l2"].append(mn["pi_shift_l2"])
                rec["mppi_flip_rate"].append(mn["mppi_flip_rate"])
                rec["mppi_spearman_rho"].append(mn["mppi_spearman_rho"])
                rec["mppi_plan_regret"].append(mn["mppi_plan_regret"])
            null_summary[null_name] = rec

        # 7. Compute CES against BOTH Rand-PCA (primary rank-k + variance-matched null) and Rand-Rank
        ces_by_null = {}
        for nkey in ("Rand-PCA", "Rand-Rank", "Rand-Norm"):
            ces_by_null[nkey] = {
                "rollout_H3": vars(compute_ces(clean_metrics["rollout_mse"]["H3"], m_leace_r1["rollout_mse"]["H3"], null_summary[nkey]["H3"], higher_is_worse=True)),
                "mppi_flip_rate": vars(compute_ces(0.0, m_leace_r1["mppi_flip_rate"], null_summary[nkey]["mppi_flip_rate"], higher_is_worse=True)),
                "mppi_plan_regret": vars(compute_ces(0.0, m_leace_r1["mppi_plan_regret"], null_summary[nkey]["mppi_plan_regret"], higher_is_worse=True)),
                "q_shift_mse": vars(compute_ces(0.0, m_leace_r1["q_shift_mse"], null_summary[nkey]["q_shift_mse"], higher_is_worse=True)),
                "rew_shift_mse": vars(compute_ces(0.0, m_leace_r1["rew_shift_mse"], null_summary[nkey]["rew_shift_mse"], higher_is_worse=True)),
            }

        # 8. Closed-loop evaluation (20 episodes Pi for LEACE, SPLICE, and 10 draws of Rand-PCA)
        pi_ret_leace = eval_closed_loop_pi(dom, task, model, hook_leace, n_episodes=20, seed_offset=5000 + 100 * seed_id)
        pi_ret_splice = eval_closed_loop_pi(dom, task, model, hook_splice, n_episodes=20, seed_offset=5000 + 100 * seed_id)
        pi_ret_nulls = [
            float(np.mean(eval_closed_loop_pi(dom, task, model, make_hook(er_n, space), n_episodes=10, seed_offset=5000 + 100 * seed_id)))
            for er_n in null_sets["Rand-PCA"][:10]
        ]
        ces_pi_return = compute_ces(
            float(np.mean(clean_pi_returns)),
            float(np.mean(pi_ret_leace)),
            pi_ret_nulls,
            higher_is_worse=False,
        )
        ces_by_null["Rand-PCA"]["pi_return"] = vars(ces_pi_return)

        mppi_ret_leace_r1, mppi_ret_leace_r2, mppi_ret_splice_r1, mppi_ret_null = [], [], [], []
        if run_mppi_closed_loop:
            mppi_ret_leace_r1 = eval_closed_loop_mppi(dom, task, model, hook_leace, "t0", n_episodes=5, seed_offset=8000 + 100 * seed_id)
            mppi_ret_leace_r2 = eval_closed_loop_mppi(dom, task, model, hook_leace, "every_step", n_episodes=5, seed_offset=8000 + 100 * seed_id)
            mppi_ret_splice_r1 = eval_closed_loop_mppi(dom, task, model, hook_splice, "t0", n_episodes=5, seed_offset=8000 + 100 * seed_id)
            mppi_ret_null = [
                float(np.mean(eval_closed_loop_mppi(dom, task, model, make_hook(er_n, space), "t0", n_episodes=3, seed_offset=8000 + 100 * seed_id)))
                for er_n in null_sets["Rand-PCA"][:5]
            ]

        # 9. Interchange patching (counterfactual causality)
        patch_res = evaluate_interchange_patching(model, X_te, Y_te, er_leace, space, n_pairs=400, seed=42 + seed_id)

        ces_flip_pca = ces_by_null["Rand-PCA"]["mppi_flip_rate"]
        quadrant = classify_quadrant(sel.selectivity, ces_flip_pca["ces_z"], ces_flip_pca["p_exceeds_null"])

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
                "leace_alpha_sal_blend": er_leace.alpha_sal_blend,
                "leace_distortion_mse": er_leace.distortion_mse(X_te),
                "rand_pca_distortion_mse": float(np.mean([e.distortion_mse(X_te) for e in null_sets["Rand-PCA"]])),
                "rand_norm_eff_rank": float(np.mean([e.rank for e in null_sets["Rand-Norm"]])),
                "splice_trace_ratio": er_splice.trace_ratio,
                "splice_distortion_mse": er_splice.distortion_mse(X_te),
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
            "null_means": {
                k: {m: float(np.mean(vals)) for m, vals in d.items()}
                for k, d in null_summary.items()
            },
            "null_stds": {
                k: {m: float(np.std(vals, ddof=1)) for m, vals in d.items()}
                for k, d in null_summary.items()
            },
            "ces_by_null": ces_by_null,
            "closed_loop": {
                "clean_pi_mean": float(np.mean(clean_pi_returns)),
                "leace_pi_mean": float(np.mean(pi_ret_leace)),
                "splice_pi_mean": float(np.mean(pi_ret_splice)),
                "rand_pca_pi_mean": float(np.mean(pi_ret_nulls)),
                "rand_pca_pi_std": float(np.std(pi_ret_nulls, ddof=1)),
                "clean_mppi_mean": float(np.mean(clean_mppi_returns)) if clean_mppi_returns else None,
                "leace_r1_mppi_mean": float(np.mean(mppi_ret_leace_r1)) if mppi_ret_leace_r1 else None,
                "leace_r2_mppi_mean": float(np.mean(mppi_ret_leace_r2)) if mppi_ret_leace_r2 else None,
                "splice_r1_mppi_mean": float(np.mean(mppi_ret_splice_r1)) if mppi_ret_splice_r1 else None,
                "rand_pca_mppi_mean": float(np.mean(mppi_ret_null)) if mppi_ret_null else None,
            },
            "interchange_patching": patch_res,
            "quadrant": quadrant,
        }
        print(
            f"  [{dom}-{task} s{seed_id} | {space}] {cname:14s} | "
            f"R2={sel.r2_real:.3f} S={sel.selectivity:.3f} pLin={post_lin.r2:.3f} pNL={post_nl.r2_max:.3f} | "
            f"Flip={m_leace_r1['mppi_flip_rate']:.3f} (PCA={np.mean(null_summary['Rand-PCA']['mppi_flip_rate']):.3f}, CES={ces_flip_pca['ces_z']:+.2f}) | "
            f"PiRet={np.mean(pi_ret_leace):.1f}/{np.mean(clean_pi_returns):.1f} (PCA={np.mean(pi_ret_nulls):.1f}) | "
            f"{quadrant}"
        )

    # Cross-concept preservation matrices (LEACE vs SPLICE)
    cross_leace = cross_concept_preservation_matrix(X_tr, X_te, concepts_tr, concepts_te, leace_erasers)
    cross_splice = cross_concept_preservation_matrix(X_tr, X_te, concepts_tr, concepts_te, splice_erasers)

    return {
        "domain": dom,
        "task": task,
        "seed": seed_id,
        "space": space,
        "n_train": int(np.sum(tr_mask)),
        "n_test": int(np.sum(te_mask)),
        "clean_metrics": clean_metrics,
        "clean_pi_returns": clean_pi_returns,
        "clean_mppi_returns": clean_mppi_returns,
        "concepts": concept_results,
        "cross_concept_leace": cross_leace,
        "cross_concept_splice": cross_splice,
        "elapsed_sec": round(time.time() - t_start, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["pendulum-swingup", "reacher-easy", "cheetah-run"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--spaces", nargs="+", default=["post_simnorm", "pre_simnorm"])
    parser.add_argument("--n-null", type=int, default=50)
    parser.add_argument("--n-episodes", type=int, default=80)
    parser.add_argument("--no-mppi-cl", action="store_true")
    args = parser.parse_args()

    os.makedirs("results/tdmpc2", exist_ok=True)
    for task_full in args.tasks:
        dom, task = task_full.split("-", 1)
        for space in args.spaces:
            for seed_id in args.seeds:
                out_path = f"results/tdmpc2/{task_full}_s{seed_id}_{space}.json"
                if os.path.exists(out_path):
                    print(f"Skipping existing {out_path}")
                    continue
                res = run_single_checkpoint(
                    dom, task, seed_id, space=space,
                    n_null=args.n_null, n_episodes=args.n_episodes,
                    run_mppi_closed_loop=not args.no_mppi_cl,
                )
                with open(out_path, "w") as f:
                    json.dump(res, f, indent=2)
                print(f"Saved {out_path} ({res['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
