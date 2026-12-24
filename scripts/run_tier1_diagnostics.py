#!/usr/bin/env python3
"""Tier 1 & Tier 2 mathematical audit verification script for ICWM 2027.

Computes and saves to results/ablations/audit_diagnostics.json under "tier1_tier2_audit":
  1. Genuine out-of-sample Mahalanobis ratios under Sigma_{zz,test} for:
     - Exact LEACE
     - Constrained SPLINCE
     - Unconstrained SPLINCE
     across TD-MPC2 (cheetah-run, reacher-easy, pendulum-swingup; 3 seeds) and LeWM PushT.
  2. Strictly out-of-sample linear guardedness (p_Lin evaluated via a fresh 50/50 episode split
     of Z_test only, never touching Z_train).
  3. Reacher-easy SR_H1 root-cause check: N_train vs d=512 and wide-alpha RidgeCV (1e-2..1e6)
     on clean vs erased 1-step rollouts for joint_pos, to_target, and joint_vel.
  4. Exact delta_PCA / delta_ref ratios on Q3 negative controls from audit_diagnostics.json.
"""

from __future__ import annotations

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
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from src.erasure import MahalanobisGuard, fit_leace, fit_splice
from src.models.lewm import FrozenLeWM
from src.models.tdmpc2 import FrozenTDMPC2
from src.probing import fit_ridge_probe, split_by_episode_id
from scripts.run_lewm_experiments import collect_pusht_trajectories
from scripts.run_tdmpc2_experiments import collect_trajectories


def oos_mahal_ratio(X_te: np.ndarray, er) -> float:
    guard_te = MahalanobisGuard.fit(X_te)
    d_clean = guard_te.distances(X_te)
    d_er = guard_te.distances(er(X_te))
    return float(np.median(d_er) / max(float(np.median(d_clean)), 1e-12))


def oos_plin_on_test_split(X_te: np.ndarray, y_te: np.ndarray, ep_te: np.ndarray, er) -> float:
    Z_er = er(X_te)
    m_tr, m_te = split_by_episode_id(ep_te, train_frac=0.5, seed=123)
    return float(fit_ridge_probe(Z_er[m_tr], y_te[m_tr], Z_er[m_te], y_te[m_te]).r2)


def wide_ridge_r2(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, alphas) -> tuple[float, float]:
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_tr)
    Xte_s = sc.transform(X_te)
    reg = RidgeCV(alphas=alphas).fit(Xtr_s, y_tr)
    pred = reg.predict(Xte_s)
    return float(r2_score(y_te, pred)), float(reg.alpha_)


def main() -> None:
    t0 = time.time()
    res = {
        "oos_mahalanobis_test_cov": {},
        "oos_plin_test_split": {},
        "reacher_sr_h1_regularization_audit": {},
    }

    # 1. TD-MPC2 across 3 tasks x 3 seeds
    for dom, task, n_ep in [("cheetah", "run", 30), ("reacher", "easy", 40), ("pendulum", "swingup", 30)]:
        task_key = f"{dom}-{task}"
        res["oos_mahalanobis_test_cov"][task_key] = {"leace": [], "splice_con": [], "splice_unc": [], "per_concept": {}}
        res["oos_plin_test_split"][task_key] = {}

        for seed_id in [1, 2, 3]:
            ckpt = f"data/checkpoints/tdmpc2/dmcontrol/{dom}-{task}-{seed_id}.pt"
            model = FrozenTDMPC2(ckpt)
            data = collect_trajectories(dom, task, model, n_episodes=n_ep, horizon_collect=5, stride=5, seed=seed_id)
            ep_ids = data["ep_ids"]
            tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)

            X_tr, X_te = data["z_post"][tr_mask], data["z_post"][te_mask]
            ep_te = ep_ids[te_mask]
            c_tr = {k: v[tr_mask] for k, v in data["concepts"].items()}
            c_te = {k: v[te_mask] for k, v in data["concepts"].items()}

            for cname in c_tr:
                er_l = fit_leace(X_tr, c_tr[cname], constrain_cov_trace=True)
                others = [c_tr[o] for o in c_tr if o != cname]
                Y_pres = np.concatenate(others, axis=1)
                er_sc = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=True)
                er_su = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=False)

                r_l = oos_mahal_ratio(X_te, er_l)
                r_sc = oos_mahal_ratio(X_te, er_sc)
                r_su = oos_mahal_ratio(X_te, er_su)
                res["oos_mahalanobis_test_cov"][task_key]["leace"].append(r_l)
                res["oos_mahalanobis_test_cov"][task_key]["splice_con"].append(r_sc)
                res["oos_mahalanobis_test_cov"][task_key]["splice_unc"].append(r_su)
                res["oos_mahalanobis_test_cov"][task_key]["per_concept"].setdefault(cname, {"leace": [], "splice_con": [], "splice_unc": []})
                res["oos_mahalanobis_test_cov"][task_key]["per_concept"][cname]["leace"].append(r_l)
                res["oos_mahalanobis_test_cov"][task_key]["per_concept"][cname]["splice_con"].append(r_sc)
                res["oos_mahalanobis_test_cov"][task_key]["per_concept"][cname]["splice_unc"].append(r_su)

                p_oos = oos_plin_on_test_split(X_te, c_te[cname], ep_te, er_l)
                res["oos_plin_test_split"][task_key].setdefault(cname, []).append(p_oos)

            # Reacher SR_H1 regularization audit
            if task_key == "reacher-easy":
                idx_te = np.where(te_mask)[0][:250]
                z0 = torch.from_numpy(data["z_post"][idx_te].astype(np.float32))
                a0 = torch.from_numpy(data["act_seq"][idx_te, 0, :].astype(np.float32))
                ep_ev = ep_ids[idx_te]
                sr_tr, sr_te = split_by_episode_id(ep_ev, train_frac=0.5, seed=99)
                with torch.no_grad():
                    z1_clean = model.step_dynamics(z0, a0).numpy().astype(np.float64)
                seed_rec = {"n_sr_tr": int(sr_tr.sum()), "n_sr_te": int(sr_te.sum()), "d": int(z1_clean.shape[1]), "concepts": {}}
                for cname in ["joint_pos", "to_target", "joint_vel"]:
                    y0 = data["concepts"][cname][idx_te]
                    er_c = fit_leace(X_tr, c_tr[cname], constrain_cov_trace=True)
                    with torch.no_grad():
                        z0_er = torch.from_numpy(er_c(data["z_post"][idx_te]).astype(np.float32))
                        z1_er = model.step_dynamics(z0_er, a0).numpy().astype(np.float64)
                    r2_c_def, a_c_def = wide_ridge_r2(z1_clean[sr_tr], y0[sr_tr], z1_clean[sr_te], y0[sr_te], np.logspace(-4, 4, 17))
                    r2_e_def, a_e_def = wide_ridge_r2(z1_er[sr_tr], y0[sr_tr], z1_er[sr_te], y0[sr_te], np.logspace(-4, 4, 17))
                    r2_c_wide, a_c_wide = wide_ridge_r2(z1_clean[sr_tr], y0[sr_tr], z1_clean[sr_te], y0[sr_te], np.logspace(-2, 7, 19))
                    r2_e_wide, a_e_wide = wide_ridge_r2(z1_er[sr_tr], y0[sr_tr], z1_er[sr_te], y0[sr_te], np.logspace(-2, 7, 19))
                    seed_rec["concepts"][cname] = {
                        "clean_default_r2": r2_c_def, "clean_default_alpha": a_c_def,
                        "erased_default_r2": r2_e_def, "erased_default_alpha": a_e_def,
                        "clean_wide_r2": r2_c_wide, "clean_wide_alpha": a_c_wide,
                        "erased_wide_r2": r2_e_wide, "erased_wide_alpha": a_e_wide,
                    }
                res["reacher_sr_h1_regularization_audit"][f"s{seed_id}"] = seed_rec

        s_l = res["oos_mahalanobis_test_cov"][task_key]["leace"]
        s_sc = res["oos_mahalanobis_test_cov"][task_key]["splice_con"]
        s_su = res["oos_mahalanobis_test_cov"][task_key]["splice_unc"]
        print(
            f"[{task_key:16s}] OOS Mahal (test cov): LEACE={np.mean(s_l):.3f} (max {np.max(s_l):.3f}) | "
            f"SPLINCE_con={np.mean(s_sc):.3f} (max {np.max(s_sc):.3f}) | "
            f"SPLINCE_unc={np.mean(s_su):.3f} (max {np.max(s_su):.3f})"
        )

    # 2. LeWM PushT
    lewm = FrozenLeWM("data/checkpoints/lewm/pusht")
    pdata = collect_pusht_trajectories(lewm, n_episodes=60, n_chunks=10, frameskip=5, seed=42)
    ep_ids = pdata["ep_ids"]
    tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)
    X_tr, X_te = pdata["z"][tr_mask], pdata["z"][te_mask]
    ep_te = ep_ids[te_mask]
    c_tr = {k: v[tr_mask] for k, v in pdata["concepts"].items()}
    c_te = {k: v[te_mask] for k, v in pdata["concepts"].items()}

    res["oos_mahalanobis_test_cov"]["lewm-pusht"] = {"leace": [], "splice_con": [], "splice_unc": [], "per_concept": {}}
    res["oos_plin_test_split"]["lewm-pusht"] = {}
    for cname in c_tr:
        er_l = fit_leace(X_tr, c_tr[cname], constrain_cov_trace=True)
        base_others = [k for k in ("agent_pos", "block_pos", "block_angle", "agent_vel") if k != cname]
        if cname == "agent_to_block":
            base_others = ["block_angle", "agent_vel"]
        Y_pres = np.concatenate([c_tr[o] for o in base_others], axis=1)
        er_sc = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=True)
        er_su = fit_splice(X_tr, c_tr[cname], Y_pres, constrain_cov_trace=False)

        r_l = oos_mahal_ratio(X_te, er_l)
        r_sc = oos_mahal_ratio(X_te, er_sc)
        r_su = oos_mahal_ratio(X_te, er_su)
        res["oos_mahalanobis_test_cov"]["lewm-pusht"]["leace"].append(r_l)
        res["oos_mahalanobis_test_cov"]["lewm-pusht"]["splice_con"].append(r_sc)
        res["oos_mahalanobis_test_cov"]["lewm-pusht"]["splice_unc"].append(r_su)
        res["oos_mahalanobis_test_cov"]["lewm-pusht"]["per_concept"][cname] = {
            "leace": [r_l], "splice_con": [r_sc], "splice_unc": [r_su]
        }
        p_oos = oos_plin_on_test_split(X_te, c_te[cname], ep_te, er_l)
        res["oos_plin_test_split"]["lewm-pusht"][cname] = [p_oos]

    s_l = res["oos_mahalanobis_test_cov"]["lewm-pusht"]["leace"]
    s_sc = res["oos_mahalanobis_test_cov"]["lewm-pusht"]["splice_con"]
    s_su = res["oos_mahalanobis_test_cov"]["lewm-pusht"]["splice_unc"]
    print(
        f"[{'lewm-pusht':16s}] OOS Mahal (test cov): LEACE={np.mean(s_l):.3f} (max {np.max(s_l):.3f}) | "
        f"SPLINCE_con={np.mean(s_sc):.3f} (max {np.max(s_sc):.3f}) | "
        f"SPLINCE_unc={np.mean(s_su):.3f} (max {np.max(s_su):.3f})"
    )

    # Print OOS p_Lin summary
    all_oos_plin = []
    for tk, cmap in res["oos_plin_test_split"].items():
        vals = [v for vs in cmap.values() for v in vs]
        all_oos_plin.extend(vals)
        print(f"  [OOS p_Lin {tk:16s}] min={min(vals):+.4f}, median={np.median(vals):+.4f}, max={max(vals):+.4f}")

    # Print Reacher SR_H1 summary
    print("\n=== Reacher SR_H1 Regularization Audit ===")
    for s, rec in res["reacher_sr_h1_regularization_audit"].items():
        print(f"  {s}: N_tr={rec['n_sr_tr']}, N_te={rec['n_sr_te']}, d={rec['d']}")
        for c, m in rec["concepts"].items():
            print(
                f"    {c:10s} | def clean={m['clean_default_r2']:+.3f} (a={m['clean_default_alpha']:.0e}) er={m['erased_default_r2']:+.3f} | "
                f"wide clean={m['clean_wide_r2']:+.3f} (a={m['clean_wide_alpha']:.0e}) er={m['erased_wide_r2']:+.3f}"
            )

    # Merge into existing audit_diagnostics.json
    diag_path = Path("results/ablations/audit_diagnostics.json")
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    # Also print Q3 negative control distortion ratios from diag
    if "lewm_q3_geometry" in diag:
        print("\n=== Q3 Negative Control Distortion Ratios (delta_PCA / delta_ref) ===")
        for k, v in diag["lewm_q3_geometry"].items():
            ratio = v["rand_pca_distortion_mse_tr_mean"] / max(v["leace_distortion_mse_tr"], 1e-12)
            print(f"  {k:18s}: d_ref={v['leace_distortion_mse_tr']:.5f}, d_pca={v['rand_pca_distortion_mse_tr_mean']:.5f}, ratio={ratio:.3f}")

    res["elapsed_sec"] = round(time.time() - t0, 1)
    diag["tier1_tier2_audit"] = res
    diag_path.write_text(json.dumps(diag, indent=2))
    print(f"\nMerged tier1_tier2_audit into {diag_path} in {res['elapsed_sec']}s")


if __name__ == "__main__":
    main()
