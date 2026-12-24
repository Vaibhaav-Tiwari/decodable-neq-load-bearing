#!/usr/bin/env python3
"""Comprehensive post-audit verification diagnostics for ICWM 2027.

Runs all 5 verification checks and saves results to results/ablations/audit_diagnostics.json:
  1. Full 3-seed donor-recipient interchange patching summary across TD-MPC2.
  2. Frozen-probe vs. re-fitted-probe SPLINCE/SPLICE off-diagonal preservation (TD-MPC2 + LeWM PushT),
     both trace-constrained and unconstrained, plus trace-blend alpha reporting.
  3. Quad/Quant-Basis LEACE collateral erasure check on other Q1 concepts (Reacher & Cheetah).
  4. Reacher SR_H1 = -5.867 root-cause diagnostic (clean rollout R^2 vs erased rollout R^2 per seed).
  5. PushT negative controls (i.i.d. Gaussian noise & trajectory-permuted agent_vel) + Q3 subspace
     cosine similarity to agent_pos / block_pos / top-3 PCs + LEACE vs Rand-PCA distortion MSE check.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MUJOCO_GL", "disabled")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from src.erasure import fit_leace, fit_splice, sample_null_erasers
from src.models.lewm import FrozenLeWM
from src.models.tdmpc2 import FrozenTDMPC2
from src.probing import (
    cross_concept_preservation_matrix,
    cross_concept_preservation_matrix_frozen,
    fit_ridge_probe,
    split_by_episode_id,
)
from src.stats import compute_ces

from scripts.run_ablation_nonlinear_erasure import build_quadratic_quantile_basis
from scripts.run_lewm_experiments import (
    collect_pusht_trajectories,
    evaluate_lewm_causal,
    make_hook as make_lewm_hook,
)
from scripts.run_tdmpc2_experiments import collect_trajectories


def mean_off_diag(mat: Dict[str, Dict[str, float]]) -> float:
    vals = []
    for i, row in mat.items():
        for j, v in row.items():
            if i != j:
                vals.append(float(v))
    return float(np.mean(vals)) if vals else 0.0


def subspace_max_cos(proj_a: np.ndarray, proj_b: np.ndarray) -> float:
    """Maximum principal-angle cosine between removed subspaces col(I - proj_a) and col(I - proj_b)."""
    da = np.eye(proj_a.shape[0]) - proj_a
    db = np.eye(proj_b.shape[0]) - proj_b
    ua, sa, _ = np.linalg.svd(da, full_matrices=False)
    ub, sb, _ = np.linalg.svd(db, full_matrices=False)
    ua = ua[:, sa > 1e-6 * max(sa.max(), 1e-12)]
    ub = ub[:, sb > 1e-6 * max(sb.max(), 1e-12)]
    if ua.shape[1] == 0 or ub.shape[1] == 0:
        return 0.0
    svals = np.linalg.svd(ua.T @ ub, compute_uv=False)
    return float(np.clip(svals[0], 0.0, 1.0))


def run_diagnostics() -> None:
    t0 = time.time()
    out: Dict = {}

    # =========================================================================
    # 1. DONOR-RECIPIENT INTERCHANGE SUMMARY (from existing TD-MPC2 JSONs)
    # =========================================================================
    print("=== [1/5] Aggregating 3-seed donor-recipient interchange patching ===")
    interchange_summary: Dict = {}
    for task in ["cheetah-run", "reacher-easy", "pendulum-swingup"]:
        task_rec: Dict[str, Dict[str, List[float]]] = {}
        for s in [1, 2, 3]:
            d = json.loads(Path(f"results/tdmpc2/{task}_s{s}_post_simnorm.json").read_text())
            for cname, cdata in d["concepts"].items():
                ip = cdata.get("interchange_patching", {})
                if cname not in task_rec:
                    task_rec[cname] = {"q_rho": [], "pi_rho": [], "pi_frac": []}
                task_rec[cname]["q_rho"].append(float(ip.get("q_shift_toward_donor_spearman", np.nan)))
                task_rec[cname]["pi_rho"].append(float(ip.get("concept_delta_vs_pi_delta_spearman", np.nan)))
                task_rec[cname]["pi_frac"].append(float(ip.get("pi_shift_toward_donor_frac", np.nan)))
        interchange_summary[task] = {
            c: {
                "q_shift_spearman_mean": float(np.nanmean(v["q_rho"])),
                "pi_delta_spearman_mean": float(np.nanmean(v["pi_rho"])),
                "pi_toward_donor_frac_mean": float(np.nanmean(v["pi_frac"])),
                "q_shift_per_seed": v["q_rho"],
            }
            for c, v in task_rec.items()
        }
    out["interchange_summary"] = interchange_summary
    for t, cs in interchange_summary.items():
        for c, m in cs.items():
            print(f"  {t:16s} {c:14s} | Q_rho={m['q_shift_spearman_mean']:+.3f} | Pi_rho={m['pi_delta_spearman_mean']:+.3f}")

    # =========================================================================
    # 2. TD-MPC2: FROZEN vs REFITTED SPLINCE + QUAD/QUANT COLLATERAL + REACHER SR_H1
    # =========================================================================
    print("\n=== [2/5] TD-MPC2 Frozen SPLINCE, Quad/Quant Collateral, & Reacher SR_H1 ===")
    splice_td: Dict = {}
    quad_collateral: Dict = {}
    reacher_sr_diag: Dict = {}

    for dom, task, n_ep in [("cheetah", "run", 30), ("reacher", "easy", 40)]:
        task_key = f"{dom}-{task}"
        splice_td[task_key] = {}
        quad_collateral[task_key] = {}

        for seed_id in [1, 2, 3]:
            ckpt = f"data/checkpoints/tdmpc2/dmcontrol/{dom}-{task}-{seed_id}.pt"
            model = FrozenTDMPC2(ckpt)
            data = collect_trajectories(dom, task, model, n_episodes=n_ep, horizon_collect=5, stride=5, seed=seed_id)
            ep_ids = data["ep_ids"]
            tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)

            X_tr, X_te = data["z_post"][tr_mask], data["z_post"][te_mask]
            c_tr = {k: v[tr_mask] for k, v in data["concepts"].items()}
            c_te = {k: v[te_mask] for k, v in data["concepts"].items()}

            # 2a. SPLINCE frozen vs refitted (constrained vs unconstrained)
            leace_ers, sp_con_ers, sp_unc_ers = {}, {}, {}
            sp_con_alphas = {}
            for cname in c_tr:
                leace_ers[cname] = fit_leace(X_tr, c_tr[cname], constrain_cov_trace=True)
                others = [c_tr[o] for o in c_tr if o != cname]
                Y_pres = np.concatenate(others, axis=1)
                sp_con = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=True)
                sp_unc = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=False)
                sp_con_ers[cname] = sp_con
                sp_unc_ers[cname] = sp_unc
                sp_con_alphas[cname] = float(sp_con.alpha_sal_blend)

            m_leace_refit = mean_off_diag(cross_concept_preservation_matrix(X_tr, X_te, c_tr, c_te, leace_ers))
            m_sp_con_refit = mean_off_diag(cross_concept_preservation_matrix(X_tr, X_te, c_tr, c_te, sp_con_ers))
            m_leace_frozen = mean_off_diag(cross_concept_preservation_matrix_frozen(X_tr, X_te, c_tr, c_te, leace_ers))
            m_sp_con_frozen = mean_off_diag(cross_concept_preservation_matrix_frozen(X_tr, X_te, c_tr, c_te, sp_con_ers))
            m_sp_unc_frozen = mean_off_diag(cross_concept_preservation_matrix_frozen(X_tr, X_te, c_tr, c_te, sp_unc_ers))

            splice_td[task_key][f"s{seed_id}"] = {
                "refitted_leace": m_leace_refit,
                "refitted_splice_constrained": m_sp_con_refit,
                "frozen_leace": m_leace_frozen,
                "frozen_splice_constrained": m_sp_con_frozen,
                "frozen_splice_unconstrained": m_sp_unc_frozen,
                "splice_constrained_alphas": sp_con_alphas,
            }
            print(
                f"  [SPLINCE {task_key} s{seed_id}] Refit: L={m_leace_refit:.4f} S={m_sp_con_refit:.4f} | "
                f"Frozen: L={m_leace_frozen:.4f} S_con={m_sp_con_frozen:.4f} S_unc={m_sp_unc_frozen:.4f} | "
                f"mean_alpha={np.mean(list(sp_con_alphas.values())):.3f}"
            )

            # 2b. Quad/Quant LEACE collateral erasure check on other concepts
            targets = ["joint_vel", "to_target"] if task_key == "reacher-easy" else ["torso_height", "forward_vel"]
            for cname in targets:
                Phi_tr = build_quadratic_quantile_basis(c_tr[cname])
                er_lin = fit_leace(X_tr, c_tr[cname], constrain_cov_trace=True)
                er_quad = fit_leace(X_tr, Phi_tr, constrain_cov_trace=True)

                X_tr_lin, X_te_lin = er_lin(X_tr), er_lin(X_te)
                X_tr_q, X_te_q = er_quad(X_tr), er_quad(X_te)

                collat_rec = {}
                for other in c_tr:
                    if other == cname:
                        continue
                    r2_clean = fit_ridge_probe(X_tr, c_tr[other], X_te, c_te[other]).r2
                    r2_after_lin = fit_ridge_probe(X_tr_lin, c_tr[other], X_te_lin, c_te[other]).r2
                    r2_after_quad = fit_ridge_probe(X_tr_q, c_tr[other], X_te_q, c_te[other]).r2
                    reg_clean = RidgeCV(alphas=np.logspace(-4, 4, 17)).fit(X_tr, c_tr[other])
                    r2_frozen_lin = float(r2_score(c_te[other], reg_clean.predict(X_te_lin)))
                    r2_frozen_quad = float(r2_score(c_te[other], reg_clean.predict(X_te_q)))
                    collat_rec[other] = {
                        "clean_r2": float(r2_clean),
                        "after_lin_leace_r2": float(r2_after_lin),
                        "after_quad_leace_r2": float(r2_after_quad),
                        "after_lin_leace_frozen_r2": float(r2_frozen_lin),
                        "after_quad_leace_frozen_r2": float(r2_frozen_quad),
                    }
                quad_collateral[task_key].setdefault(cname, {})[f"s{seed_id}"] = {
                    "quad_rank": er_quad.rank,
                    "collateral": collat_rec,
                }

            # 2c. Reacher SR_H1 diagnostic (clean rollout R^2 vs erased rollout R^2)
            if task_key == "reacher-easy":
                idx_te = np.where(te_mask)[0][:250]
                z0 = torch.from_numpy(data["z_post"][idx_te].astype(np.float32))
                a0 = torch.from_numpy(data["act_seq"][idx_te, 0, :].astype(np.float32))
                y0 = data["concepts"]["joint_vel"][idx_te]
                ep_ev = ep_ids[idx_te]
                sr_tr, sr_te = split_by_episode_id(ep_ev, train_frac=0.5, seed=99)
                with torch.no_grad():
                    z1_clean = model.step_dynamics(z0, a0).numpy().astype(np.float64)
                    er_jv = fit_leace(X_tr, c_tr["joint_vel"], constrain_cov_trace=True)
                    z0_er = torch.from_numpy(er_jv(data["z_post"][idx_te]).astype(np.float32))
                    z1_er = model.step_dynamics(z0_er, a0).numpy().astype(np.float64)
                r2_clean_h1 = fit_ridge_probe(z1_clean[sr_tr], y0[sr_tr], z1_clean[sr_te], y0[sr_te]).r2
                r2_er_h1 = fit_ridge_probe(z1_er[sr_tr], y0[sr_tr], z1_er[sr_te], y0[sr_te]).r2
                reacher_sr_diag[f"s{seed_id}"] = {
                    "clean_h1_rollout_r2": float(r2_clean_h1),
                    "erased_h1_rollout_r2": float(r2_er_h1),
                    "y0_te_var": float(np.var(y0[sr_te])),
                    "y0_tr_var": float(np.var(y0[sr_tr])),
                    "z1_mse_clean_vs_er": float(np.mean((z1_clean - z1_er) ** 2)),
                }
                print(
                    f"  [Reacher SR_H1 s{seed_id}] Clean H1 R2={r2_clean_h1:+.3f} | "
                    f"Erased H1 R2={r2_er_h1:+.3f} | y_tr_var={np.var(y0[sr_tr]):.4f} y_te_var={np.var(y0[sr_te]):.4f}"
                )

    out["splice_tdmpc2"] = splice_td
    out["quad_collateral"] = quad_collateral
    out["reacher_sr_diag"] = reacher_sr_diag

    # =========================================================================
    # 3. LEWM PUSHT: NEGATIVE CONTROLS (i.i.d. NOISE & PERMUTED agent_vel) + Q3 GEOMETRY + FROZEN SPLINCE
    # =========================================================================
    print("\n=== [3/5] LeWM PushT Negative Controls, Q3 Subspace Geometry, & Frozen SPLINCE ===")
    lewm = FrozenLeWM("data/checkpoints/lewm/pusht")
    pdata = collect_pusht_trajectories(lewm, n_episodes=60, n_chunks=10, frameskip=5, seed=42)
    ep_ids = pdata["ep_ids"]
    tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)
    X_tr, X_te = pdata["z"][tr_mask], pdata["z"][te_mask]
    c_tr = {k: v[tr_mask] for k, v in pdata["concepts"].items()}
    c_te = {k: v[te_mask] for k, v in pdata["concepts"].items()}

    # 3a. Frozen vs Refitted SPLINCE on LeWM
    leace_l, sp_con_l, sp_unc_l = {}, {}, {}
    for cname in c_tr:
        leace_l[cname] = fit_leace(X_tr, c_tr[cname], constrain_cov_trace=True)
        base_others = [k for k in ("agent_pos", "block_pos", "block_angle", "agent_vel") if k != cname]
        if cname == "agent_to_block":
            base_others = ["block_angle", "agent_vel"]
        Y_pres = np.concatenate([c_tr[o] for o in base_others], axis=1)
        sp_con_l[cname] = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=True)
        sp_unc_l[cname] = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=False)

    out["splice_lewm"] = {
        "refitted_leace": mean_off_diag(cross_concept_preservation_matrix(X_tr, X_te, c_tr, c_te, leace_l)),
        "refitted_splice_constrained": mean_off_diag(cross_concept_preservation_matrix(X_tr, X_te, c_tr, c_te, sp_con_l)),
        "frozen_leace": mean_off_diag(cross_concept_preservation_matrix_frozen(X_tr, X_te, c_tr, c_te, leace_l)),
        "frozen_splice_constrained": mean_off_diag(cross_concept_preservation_matrix_frozen(X_tr, X_te, c_tr, c_te, sp_con_l)),
        "frozen_splice_unconstrained": mean_off_diag(cross_concept_preservation_matrix_frozen(X_tr, X_te, c_tr, c_te, sp_unc_l)),
        "splice_constrained_alphas": {k: float(v.alpha_sal_blend) for k, v in sp_con_l.items()},
    }
    print(f"  [SPLINCE LeWM] Refit: L={out['splice_lewm']['refitted_leace']:.4f} S={out['splice_lewm']['refitted_splice_constrained']:.4f} | Frozen: L={out['splice_lewm']['frozen_leace']:.4f} S_con={out['splice_lewm']['frozen_splice_constrained']:.4f} S_unc={out['splice_lewm']['frozen_splice_unconstrained']:.4f}")

    # 3b. Subspace cosine similarity & distortion MSE comparison
    rng = np.random.default_rng(777)
    v_iid_tr = rng.normal(size=(X_tr.shape[0], 2))

    # Trajectory-permuted agent_vel
    tr_eps = np.unique(ep_ids[tr_mask])
    shuf_eps = rng.permutation(tr_eps)
    ep_blocks = [c_tr["agent_vel"][ep_ids[tr_mask] == e] for e in shuf_eps]
    perm_tr = np.concatenate(ep_blocks, axis=0)[: X_tr.shape[0]]

    er_iid = fit_leace(X_tr, v_iid_tr, constrain_cov_trace=True)
    er_perm = fit_leace(X_tr, perm_tr, constrain_cov_trace=True)

    xc = X_tr - X_tr.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    P_top3 = np.eye(X_tr.shape[1]) - vt[:3].T @ vt[:3]

    q3_geom = {}
    for name, er in [
        ("agent_vel", leace_l["agent_vel"]),
        ("v_iid_noise", er_iid),
        ("v_perm_agent_vel", er_perm),
        ("block_pos", leace_l["block_pos"]),
        ("agent_pos", leace_l["agent_pos"]),
    ]:
        nulls = sample_null_erasers(X_tr, er, n_draws=20, seed=42)["Rand-PCA"]
        null_mses = [float(en.distortion_mse(X_tr)) for en in nulls]
        q3_geom[name] = {
            "leace_distortion_mse_tr": float(er.distortion_mse(X_tr)),
            "rand_pca_distortion_mse_tr_mean": float(np.mean(null_mses)),
            "cos_with_agent_pos": subspace_max_cos(er.proj, leace_l["agent_pos"].proj),
            "cos_with_block_pos": subspace_max_cos(er.proj, leace_l["block_pos"].proj),
            "cos_with_top3_pcs": subspace_max_cos(er.proj, P_top3),
        }
        print(
            f"  [Q3 Geom {name:16s}] dMSE={q3_geom[name]['leace_distortion_mse_tr']:.5f} vs null={q3_geom[name]['rand_pca_distortion_mse_tr_mean']:.5f} | "
            f"cos(agent_pos)={q3_geom[name]['cos_with_agent_pos']:.3f} cos(block_pos)={q3_geom[name]['cos_with_block_pos']:.3f} cos(top3PC)={q3_geom[name]['cos_with_top3_pcs']:.3f}"
        )

    # 3c. Run actual LeWM causal rollout + CEM planning on v_iid_noise and v_perm_agent_vel!
    test_ep_set = set(np.unique(ep_ids[te_mask]).tolist())
    win_te_mask = np.isin(pdata["win_ep"], list(test_ep_set))
    z_hist_te = pdata["win_z_hist"][win_te_mask]
    act_seq_te = pdata["win_act_seq"][win_te_mask]
    z_fut_te = pdata["win_z_fut"][win_te_mask]
    z_goal_te = pdata["win_z_goal"][win_te_mask]

    z_hist_ev = torch.from_numpy(z_hist_te)
    act_seq_ev = torch.from_numpy(act_seq_te)
    z_fut_ev = torch.from_numpy(z_fut_te)

    rng_cem = np.random.default_rng(77)
    M = min(32, len(z_hist_te))
    K_c = 24
    cem_idx = rng_cem.choice(len(z_hist_te), size=M, replace=False)
    base_acts = act_seq_ev[cem_idx]
    noise = torch.from_numpy(rng_cem.normal(0.0, 0.15, size=(M, K_c, 5, 10)).astype(np.float32))
    cand_acts = (base_acts.unsqueeze(1) + noise).clamp(0.0, 1.0)
    cand_acts[:, 0, :, :] = base_acts
    z_goal_cem = torch.from_numpy(z_goal_te[cem_idx])

    with torch.no_grad():
        zh_m = z_hist_ev[cem_idx].unsqueeze(1).expand(M, K_c, -1, -1).reshape(M * K_c, 3, -1)
        p_clean = lewm.rollout(zh_m, cand_acts.reshape(M * K_c, 5, 10))[:, -1, :].reshape(M, K_c, -1)
        clean_costs = torch.mean((p_clean - z_goal_cem.unsqueeze(1)) ** 2, dim=-1)

    clean_m = evaluate_lewm_causal(
        lewm, z_hist_ev, act_seq_ev, z_fut_ev, None, "none",
        cem_idx, cand_acts, z_goal_cem, clean_costs,
    )
    neg_ctrl = {}
    for name, er in [("agent_vel", leace_l["agent_vel"]), ("v_iid_noise", er_iid), ("v_perm_agent_vel", er_perm)]:
        m_er = evaluate_lewm_causal(
            lewm, z_hist_ev, act_seq_ev, z_fut_ev, make_lewm_hook(er), "t0",
            cem_idx, cand_acts, z_goal_cem, clean_costs,
        )
        nulls = sample_null_erasers(X_tr, er, n_draws=20, seed=99)["Rand-PCA"]
        null_h3, null_reg, null_flip = [], [], []
        for en in nulls:
            mn = evaluate_lewm_causal(
                lewm, z_hist_ev, act_seq_ev, z_fut_ev, make_lewm_hook(en), "t0",
                cem_idx, cand_acts, z_goal_cem, clean_costs,
            )
            null_h3.append(mn["rollout_mse"]["H3"])
            null_reg.append(mn["cem_plan_regret"])
            null_flip.append(mn["cem_flip_rate"])
        ces_h3 = compute_ces(clean_m["rollout_mse"]["H3"], m_er["rollout_mse"]["H3"], null_h3, higher_is_worse=True)
        ces_reg = compute_ces(0.0, m_er["cem_plan_regret"], null_reg, higher_is_worse=True)
        ces_flip = compute_ces(0.0, m_er["cem_flip_rate"], null_flip, higher_is_worse=True)
        neg_ctrl[name] = {
            "H3_erased": float(m_er["rollout_mse"]["H3"]),
            "H3_null_mean": float(np.mean(null_h3)),
            "H3_ces": vars(ces_h3),
            "regret_ces": vars(ces_reg),
            "flip_ces": vars(ces_flip),
        }
        print(
            f"  [NegCtrl {name:16s}] H3 CES={ces_h3.ces_z:+.2f} (p={ces_h3.p_exceeds_null:.2f}) | "
            f"Regret CES={ces_reg.ces_z:+.2f} (p={ces_reg.p_exceeds_null:.2f}) | "
            f"Flip CES={ces_flip.ces_z:+.2f} (p={ces_flip.p_exceeds_null:.2f})"
        )

    out["lewm_q3_geometry"] = q3_geom
    out["lewm_negative_controls"] = neg_ctrl
    out["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = Path("results/ablations/audit_diagnostics.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    run_diagnostics()
