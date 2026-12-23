"""Aggregate and statistically analyze all ICWM 2027 concept erasure experiments.

Reads JSON outputs from:
  - Family 1: results/tdmpc2/*.json (3 tasks x 3 seeds x 2 spaces = 18 runs)
  - Family 2: results/lewm/pusht.json
  - Family 3: results/dinowm/pusht.json

Computes cross-seed IQM, mean/std, 95% bootstrap CIs, multi-pathway CES
(Rollout Dynamics, Planning Flip/Regret, Reward/Value), Regime 1 vs Regime 2
self-repair amplification, Pre-SimNorm vs Post-SimNorm comparisons, SPLICE vs
LEACE off-diagonal preservation, Mahalanobis manifold compliance, and interchange
patching summaries. Saves structured JSON to results/summary_tables.json and
prints human-readable audit tables.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from src.stats import bootstrap_mean_ci, classify_quadrant, iqm


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "iqm": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    ci = bootstrap_mean_ci(arr, n_boot=2000, seed=42)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "iqm": float(iqm(arr)),
        "ci_lo": float(ci.ci_low),
        "ci_hi": float(ci.ci_high),
        "n": int(arr.size),
    }


def _multi_pathway_quadrant(selectivity: float, pathway_ces: Dict[str, Tuple[float, float]], post_nl: float) -> Tuple[str, str]:
    """Classify concept using strongest causal pathway (dynamics, planning, or value).

    Prioritizes pathways that satisfy statistical significance (p >= 0.95 and z >= 2.0)
    so a single-seed outlier on a non-significant pathway cannot mask a consistent
    multi-seed significant pathway. Returns (quadrant_code, best_pathway_name).
    """
    sig_candidates = [(pname, z, p) for pname, (z, p) in pathway_ces.items() if z >= 2.0 and p >= 0.95]
    if sig_candidates:
        best_name, best_z, best_p = max(sig_candidates, key=lambda t: (t[2], t[1]))
    else:
        best_name, best_z, best_p = max(((pname, z, p) for pname, (z, p) in pathway_ces.items()), key=lambda t: t[1])
    q = classify_quadrant(selectivity, best_z, best_p)
    if q == "Q2_epiphenomenal_decodable" and post_nl >= 0.50:
        q = "Q2a_nonlinearly_redundant_decodable"
    elif q == "Q2_epiphenomenal_decodable":
        q = "Q2b_pure_epiphenomenal_decodable"
    return q, best_name


def aggregate_tdmpc2() -> Dict[str, Any]:
    files = sorted(glob.glob("results/tdmpc2/*.json"))
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for fp in files:
        d = _load_json(fp)
        key = (f"{d['domain']}-{d['task']}", d["space"])
        grouped.setdefault(key, []).append(d)

    out: Dict[str, Any] = {"n_files": len(files), "groups": {}}
    for (task_name, space), runs in sorted(grouped.items()):
        runs = sorted(runs, key=lambda r: r["seed"])
        concept_names = list(runs[0]["concepts"].keys())
        g_key = f"{task_name}|{space}"
        concept_agg: Dict[str, Any] = {}

        for cname in concept_names:
            cs = [r["concepts"][cname] for r in runs]
            r2_lin = [c["decodability"]["r2_lin"] for c in cs]
            sel = [c["decodability"]["selectivity"] for c in cs]
            p_lin = [c["decodability"]["post_leace_r2_lin"] for c in cs]
            p_mlp = [c["decodability"]["post_leace_r2_mlp"] for c in cs]
            p_quad = [c["decodability"]["post_leace_r2_quad"] for c in cs]
            p_nl = [c["decodability"]["post_leace_r2_nl_max"] for c in cs]

            # CES vs Rand-PCA across all 5 causal pathways
            pathways = ["rollout_H3", "mppi_flip_rate", "mppi_plan_regret", "rew_shift_mse", "q_shift_mse"]
            ces_pca = {}
            ces_rank = {}
            for pw in pathways:
                zs = [c["ces_by_null"]["Rand-PCA"][pw]["ces_z"] for c in cs]
                ps = [c["ces_by_null"]["Rand-PCA"][pw]["p_exceeds_null"] for c in cs]
                ces_pca[pw] = {"ces_z": _mean_std(zs), "p_exceeds_null": _mean_std(ps)}
                zs_r = [c["ces_by_null"]["Rand-Rank"][pw]["ces_z"] for c in cs]
                ces_rank[pw] = {"ces_z": _mean_std(zs_r)}

            # Raw metrics R1 vs R2 & Self-Repair
            r1_h3 = [c["leace_r1"]["rollout_mse"]["H3"] for c in cs]
            r2_h3 = [c["leace_r2"]["rollout_mse"]["H3"] for c in cs]
            pca_h3 = [c["null_means"]["Rand-PCA"]["H3"] for c in cs]

            r1_flip = [c["leace_r1"]["mppi_flip_rate"] for c in cs]
            r2_flip = [c["leace_r2"]["mppi_flip_rate"] for c in cs]
            pca_flip = [c["null_means"]["Rand-PCA"]["mppi_flip_rate"] for c in cs]

            r1_rho = [c["leace_r1"]["mppi_spearman_rho"] for c in cs]
            r2_rho = [c["leace_r2"]["mppi_spearman_rho"] for c in cs]

            r1_reg = [c["leace_r1"]["mppi_plan_regret"] for c in cs]
            r2_reg = [c["leace_r2"]["mppi_plan_regret"] for c in cs]
            pca_reg = [c["null_means"]["Rand-PCA"]["mppi_plan_regret"] for c in cs]

            sr_h1 = [c["self_repair_r2"]["H1"] for c in cs]
            sr_h3 = [c["self_repair_r2"]["H3"] for c in cs]

            # Closed-loop pi return
            clean_pi = [c["closed_loop"]["clean_pi_mean"] for c in cs]
            leace_pi = [c["closed_loop"]["leace_pi_mean"] for c in cs]
            splice_pi = [c["closed_loop"]["splice_pi_mean"] for c in cs]
            pca_pi = [c["closed_loop"]["rand_pca_pi_mean"] for c in cs]

            # Interchange patching
            ic_pi_sp = [c["interchange_patching"]["concept_delta_vs_pi_delta_spearman"] for c in cs]
            ic_q_sp = [c["interchange_patching"]["q_shift_toward_donor_spearman"] for c in cs]

            # Mahalanobis
            maha_nat_p95 = [c["eraser_diagnostics"]["maha_natural_p95"] for c in cs]
            maha_leace_med = [c["eraser_diagnostics"]["maha_leace_median"] for c in cs]
            maha_leace_p95 = [c["eraser_diagnostics"]["maha_leace_p95"] for c in cs]

            # Off-diagonal preservation: LEACE vs SPLICE
            off_leace, off_splice = [], []
            for r in runs:
                for other in concept_names:
                    if other != cname:
                        off_leace.append(r["cross_concept_leace"][cname][other])
                        off_splice.append(r["cross_concept_splice"][cname][other])

            pw_tuples = {pw: (ces_pca[pw]["ces_z"]["mean"], ces_pca[pw]["p_exceeds_null"]["mean"]) for pw in pathways}
            quad, best_pw = _multi_pathway_quadrant(float(np.mean(sel)), pw_tuples, float(np.mean(p_nl)))

            concept_agg[cname] = {
                "seeds": [r["seed"] for r in runs],
                "dim": cs[0]["dim"],
                "decodability": {
                    "r2_lin": _mean_std(r2_lin),
                    "selectivity": _mean_std(sel),
                    "post_leace_r2_lin": _mean_std(p_lin),
                    "post_leace_r2_mlp": _mean_std(p_mlp),
                    "post_leace_r2_quad": _mean_std(p_quad),
                    "post_leace_r2_nl_max": _mean_std(p_nl),
                },
                "ces_rand_pca": ces_pca,
                "ces_rand_rank": ces_rank,
                "dynamics_and_planning": {
                    "leace_r1_H3": _mean_std(r1_h3),
                    "leace_r2_H3": _mean_std(r2_h3),
                    "pca_H3": _mean_std(pca_h3),
                    "leace_r1_flip": _mean_std(r1_flip),
                    "leace_r2_flip": _mean_std(r2_flip),
                    "pca_flip": _mean_std(pca_flip),
                    "leace_r1_rho": _mean_std(r1_rho),
                    "leace_r2_rho": _mean_std(r2_rho),
                    "leace_r1_regret": _mean_std(r1_reg),
                    "leace_r2_regret": _mean_std(r2_reg),
                    "pca_regret": _mean_std(pca_reg),
                    "self_repair_H1": _mean_std(sr_h1),
                    "self_repair_H3": _mean_std(sr_h3),
                },
                "closed_loop_pi": {
                    "clean": _mean_std(clean_pi),
                    "leace": _mean_std(leace_pi),
                    "splice": _mean_std(splice_pi),
                    "rand_pca": _mean_std(pca_pi),
                },
                "interchange": {
                    "concept_vs_pi_spearman": _mean_std(ic_pi_sp),
                    "q_toward_donor_spearman": _mean_std(ic_q_sp),
                },
                "manifold": {
                    "maha_natural_p95": _mean_std(maha_nat_p95),
                    "maha_leace_median": _mean_std(maha_leace_med),
                    "maha_leace_p95": _mean_std(maha_leace_p95),
                },
                "off_diagonal_preservation": {
                    "leace_mean_r2": float(np.mean(off_leace)) if off_leace else float("nan"),
                    "splice_mean_r2": float(np.mean(off_splice)) if off_splice else float("nan"),
                    "splice_gain": float(np.mean(off_splice) - np.mean(off_leace)) if off_leace else 0.0,
                },
                "multi_pathway_quadrant": quad,
                "strongest_pathway": best_pw,
            }

        out["groups"][g_key] = concept_agg
    return out


def aggregate_pusht_family(path: str, horizon_key: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {"status": "missing"}
    d = _load_json(path)
    out: Dict[str, Any] = {
        "model": d["model"],
        "n_train": d["n_train"],
        "n_test": d["n_test"],
        "clean_metrics": d["clean_metrics"],
        "concepts": {},
    }
    cnames = list(d["concepts"].keys())
    for cname, c in d["concepts"].items():
        ces_pca = c["ces_by_null"]["Rand-PCA"]
        pw_keys = [f"rollout_{horizon_key}", "cem_flip_rate", "cem_plan_regret"]
        pw_tuples = {pw: (ces_pca[pw]["ces_z"], ces_pca[pw]["p_exceeds_null"]) for pw in pw_keys}
        quad, best_pw = _multi_pathway_quadrant(
            c["decodability"]["selectivity"],
            pw_tuples,
            c["decodability"]["post_leace_r2_nl_max"],
        )
        off_l = [d["cross_concept_leace"][cname][o] for o in cnames if o != cname]
        off_s = [d["cross_concept_splice"][cname][o] for o in cnames if o != cname]
        out["concepts"][cname] = {
            "dim": c["dim"],
            "decodability": c["decodability"],
            "ces_rand_pca": {pw: {"ces_z": ces_pca[pw]["ces_z"], "p": ces_pca[pw]["p_exceeds_null"]} for pw in pw_keys},
            "ces_rand_rank": {pw: {"ces_z": c["ces_by_null"]["Rand-Rank"][pw]["ces_z"], "p": c["ces_by_null"]["Rand-Rank"][pw]["p_exceeds_null"]} for pw in pw_keys},
            "leace_r1": c["leace_r1"],
            "leace_r2": c["leace_r2"],
            "null_pca_means": c["null_means"]["Rand-PCA"],
            "self_repair_r2": c["self_repair_r2"],
            "manifold": {
                "maha_natural_p95": c["eraser_diagnostics"]["maha_natural_p95"],
                "maha_leace_median": c["eraser_diagnostics"]["maha_leace_median"],
                "maha_leace_p95": c["eraser_diagnostics"]["maha_leace_p95"],
            },
            "off_diagonal_preservation": {
                "leace_mean_r2": float(np.mean(off_l)),
                "splice_mean_r2": float(np.mean(off_s)),
                "splice_gain": float(np.mean(off_s) - np.mean(off_l)),
            },
            "interchange": c.get("interchange_patching"),
            "multi_pathway_quadrant": quad,
            "strongest_pathway": best_pw,
        }
    return out


def print_audit_report(summary: Dict[str, Any]) -> None:
    print("=" * 110)
    print("ICWM 2027 CROSS-FAMILY CONCEPT ERASURE AUDIT")
    print("=" * 110)

    print(f"\n[FAMILY 1: TD-MPC2] ({summary['tdmpc2']['n_files']} runs loaded)")
    for g_key, concepts in summary["tdmpc2"]["groups"].items():
        print(f"\n--- {g_key} ---")
        hdr = f"{'Concept':14s} | {'R2':5s} {'Sel':5s} {'pLin':6s} {'pNL':5s} | {'H3_CES':7s} {'Flip_CES':8s} {'Reg_CES':7s} {'Rew_CES':7s} {'Q_CES':7s} | {'SR_H1':5s} {'R1->R2_Flip':11s} | {'Quadrant (Strongest)'}"
        print(hdr)
        print("-" * len(hdr))
        for cname, c in concepts.items():
            dec = c["decodability"]
            cp = c["ces_rand_pca"]
            dp = c["dynamics_and_planning"]
            print(
                f"{cname:14s} | {dec['r2_lin']['mean']:5.3f} {dec['selectivity']['mean']:5.3f} "
                f"{dec['post_leace_r2_lin']['mean']:+6.3f} {dec['post_leace_r2_nl_max']['mean']:5.3f} | "
                f"{cp['rollout_H3']['ces_z']['mean']:+7.2f} {cp['mppi_flip_rate']['ces_z']['mean']:+8.2f} "
                f"{cp['mppi_plan_regret']['ces_z']['mean']:+7.2f} {cp['rew_shift_mse']['ces_z']['mean']:+7.2f} "
                f"{cp['q_shift_mse']['ces_z']['mean']:+7.2f} | "
                f"{dp['self_repair_H1']['mean']:5.3f} {dp['leace_r1_flip']['mean']:.2f}->{dp['leace_r2_flip']['mean']:.2f}   | "
                f"{c['multi_pathway_quadrant']} ({c['strongest_pathway']})"
            )

    for fam_label, fam_key, hkey in [
        ("FAMILY 2: LeWM PushT", "lewm_pusht", "H3"),
        ("FAMILY 3: DINO-WM PushT", "dinowm_pusht", "H2"),
    ]:
        fam = summary[fam_key]
        print(f"\n[{fam_label}]")
        if fam.get("status") == "missing":
            print("  (not yet saved)")
            continue
        hdr = f"{'Concept':14s} | {'R2':5s} {'Sel':5s} {'pLin':6s} {'pNL':5s} | {hkey+'_CES':7s} {'Flip_CES':8s} {'Reg_CES':7s} | {'SR_H1':5s} {'R1->R2_Flip':11s} {'SPLICE_d':8s} | {'Quadrant (Strongest)'}"
        print(hdr)
        print("-" * len(hdr))
        for cname, c in fam["concepts"].items():
            dec = c["decodability"]
            cp = c["ces_rand_pca"]
            print(
                f"{cname:14s} | {dec['r2_lin']:5.3f} {dec['selectivity']:5.3f} "
                f"{dec['post_leace_r2_lin']:+6.3f} {dec['post_leace_r2_nl_max']:5.3f} | "
                f"{cp[f'rollout_{hkey}']['ces_z']:+7.2f} {cp['cem_flip_rate']['ces_z']:+8.2f} "
                f"{cp['cem_plan_regret']['ces_z']:+7.2f} | "
                f"{c['self_repair_r2']['H1']:5.3f} {c['leace_r1']['cem_flip_rate']:.2f}->{c['leace_r2']['cem_flip_rate']:.2f}   "
                f"{c['off_diagonal_preservation']['splice_gain']:+8.3f} | "
                f"{c['multi_pathway_quadrant']} ({c['strongest_pathway']})"
            )


def main() -> None:
    summary = {
        "tdmpc2": aggregate_tdmpc2(),
        "lewm_pusht": aggregate_pusht_family("results/lewm/pusht.json", "H3"),
        "dinowm_pusht": aggregate_pusht_family("results/dinowm/pusht.json", "H2"),
    }
    os.makedirs("results", exist_ok=True)
    with open("results/summary_tables.json", "w") as f:
        json.dump(summary, f, indent=2)
    print_audit_report(summary)
    print("\nSaved results/summary_tables.json")


if __name__ == "__main__":
    main()
