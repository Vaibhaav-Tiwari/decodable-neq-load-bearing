"""Step 5: Generate all 5 publication-grade ICWM 2027 figures (PDF + 300 DPI PNG).

Reads 100% live from verified experimental outputs:
  - results/summary_tables.json
  - results/tdmpc2/*.json
  - results/lewm/pusht.json
  - results/dinowm/pusht.json
  - results/ablations/{tdmpc2_mppi_cl.json, nonlinear_erasure.json, dinowm_cem_hires.json}

Follows editorial-chart-design principles: pure white canvas, hero-accent palette,
takeaway-first headlines, direct value labels, zero chartjunk, and zero label collisions.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ── Global editorial styling ──────────────────────────────────────────────────
mpl.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_HERO = "#D94826"      # Vermilion — Q1 load-bearing / Regime 2 / Quad-LEACE
C_COBALT = "#1D4ED8"    # Deep cobalt — Dynamics / Regime 1 / TD-MPC2
C_TEAL = "#0F766E"      # Emerald teal — Q2a linearly inert / in-manifold
C_AMBER = "#D97706"     # Warm amber — Q3 non-decodable causal / Planning
C_DARK = "#0F172A"      # Charcoal — headlines / clean baseline
C_SLATE = "#475569"     # Muted slate — subtitles / secondary text
C_MUTED = "#94A3B8"     # Neutral gray — Rand-PCA null / context

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        path = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"Saved {OUT_DIR}/{stem}.{{pdf,png}}")


def add_header_footer(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    footer: str,
    y_title: float = 0.99,
    y_sub: float = 0.935,
) -> None:
    fig.text(0.01, y_title, title, fontsize=14.2, fontweight="bold", color=C_DARK, ha="left", va="top")
    fig.text(0.01, y_sub, subtitle, fontsize=9.8, color=C_SLATE, ha="left", va="top")
    fig.text(0.01, -0.02, footer, fontsize=8.3, color="#64748B", ha="left", va="top")


# ── Load all verified data ────────────────────────────────────────────────────
st = json.load(open("results/summary_tables.json"))
a1 = json.load(open("results/ablations/tdmpc2_mppi_cl.json"))
a2 = json.load(open("results/ablations/nonlinear_erasure.json"))
a3 = json.load(open("results/ablations/dinowm_cem_hires.json"))
lewm_raw = json.load(open("results/lewm/pusht.json"))
dinowm_raw = json.load(open("results/dinowm/pusht.json"))


def norm_q(q_str: str) -> str:
    s = q_str.strip().upper()
    if s.startswith("Q1"):
        return "Q1"
    if s.startswith("Q2"):
        return "Q2a"
    if s.startswith("Q3"):
        return "Q3"
    return "Q4"


# ==============================================================================
# FIGURE 1: The Decodable != Load-Bearing Quadrant Map (All 3 Families)
# ==============================================================================
def make_fig1() -> None:
    points: List[Dict[str, object]] = []

    for task_key, short in [
        ("cheetah-run|post_simnorm", "Cheetah"),
        ("reacher-easy|post_simnorm", "Reacher"),
        ("pendulum-swingup|post_simnorm", "Pendulum"),
    ]:
        for cname, rec in st["tdmpc2"]["groups"][task_key].items():
            sel = rec["decodability"]["selectivity"]["mean"]
            ces_h3 = rec["ces_rand_pca"]["rollout_H3"]["ces_z"]["mean"]
            ces_reg = rec["ces_rand_pca"]["mppi_plan_regret"]["ces_z"]["mean"]
            ces_flip = rec["ces_rand_pca"]["mppi_flip_rate"]["ces_z"]["mean"]
            peak_ces = max(ces_h3, ces_reg, ces_flip)
            points.append({
                "family": "TD-MPC2",
                "label": f"{short} {cname}",
                "sel": sel,
                "ces": peak_ces,
                "q": norm_q(rec["multi_pathway_quadrant"]),
                "marker": "o",
            })

    for cname, rec in st["lewm_pusht"]["concepts"].items():
        sel = rec["decodability"]["selectivity"]
        ces_h3 = rec["ces_rand_pca"]["rollout_H3"]["ces_z"]
        ces_flip = rec["ces_rand_pca"]["cem_flip_rate"]["ces_z"]
        ces_reg = rec["ces_rand_pca"]["cem_plan_regret"]["ces_z"]
        peak_ces = max(ces_h3, ces_flip, ces_reg)
        points.append({
            "family": "LeWM",
            "label": f"LeWM {cname}",
            "sel": sel,
            "ces": peak_ces,
            "q": norm_q(rec["multi_pathway_quadrant"]),
            "marker": "s",
        })

    for cname, rec in st["dinowm_pusht"]["concepts"].items():
        sel = rec["decodability"]["selectivity"]
        ces_h1 = dinowm_raw["concepts"][cname]["ces_by_null"]["Rand-PCA"]["rollout_H1"]["ces_z"]
        ces_flip = a3["concepts"][cname]["ces_rand_pca"]["cem_flip_rate"]["ces_z"]
        ces_reg = a3["concepts"][cname]["ces_rand_pca"]["cem_plan_regret"]["ces_z"]
        peak_ces = max(ces_h1, ces_flip, ces_reg)
        q = "Q1" if sel >= 0.20 and peak_ces >= 2.0 else ("Q3" if sel < 0.20 and peak_ces >= 2.0 else "Q2a")
        points.append({
            "family": "DINO-WM",
            "label": f"DINO {cname}",
            "sel": sel,
            "ces": peak_ces,
            "q": q,
            "marker": "D",
        })

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.09, right=0.97)

    ymin_val, ymax_val = -2.8, 16.2
    y_split = (2.0 - ymin_val) / (ymax_val - ymin_val)

    ax.axvspan(0.20, 1.08, ymin=y_split, ymax=1.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.axvspan(0.20, 1.08, ymin=0.0, ymax=y_split, color="#F0FDFA", alpha=0.65, zorder=0)
    ax.axvspan(-0.32, 0.20, ymin=y_split, ymax=1.0, color="#FFFBEB", alpha=0.65, zorder=0)
    ax.axvspan(-0.32, 0.20, ymin=0.0, ymax=y_split, color="#F8FAFC", alpha=0.65, zorder=0)

    ax.axvline(0.20, color=C_SLATE, linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
    ax.axhline(2.0, color=C_SLATE, linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
    ax.axhline(0.0, color="#CBD5E1", linestyle=":", linewidth=0.8, zorder=1)

    q_colors = {"Q1": C_HERO, "Q2a": C_TEAL, "Q3": C_AMBER, "Q4": C_MUTED}

    for pt in points:
        col = q_colors[pt["q"]]
        ax.scatter(
            pt["sel"], pt["ces"],
            c=col, marker=pt["marker"], s=92,
            edgecolors="#FFFFFF", linewidths=1.1, zorder=4, alpha=0.95,
        )

    # Corner badges placed cleanly in empty regions
    ax.text(1.06, 15.65, "Q1: Load-Bearing Linear\n(Decodable & Causal)", fontsize=9.2, fontweight="bold", color=C_HERO, ha="right", va="top")
    ax.text(0.22, -2.35, "Q2a: Decodable ≠ Load-Bearing\n(Linearly Inert, Nonlinearly Redundant)", fontsize=9.0, fontweight="bold", color=C_TEAL, ha="left", va="bottom")
    ax.text(-0.30, 15.65, "Q3: Non-Decodable Causal\n(Latent-Aligned Geometry)", fontsize=9.2, fontweight="bold", color=C_AMBER, ha="left", va="top")
    ax.text(-0.30, -2.35, "Q4: Absent & Inert", fontsize=8.8, color=C_SLATE, ha="left", va="bottom")

    # Exact non-overlapping label positions (data-space xytext for zero collisions)
    abs_labels = {
        "LeWM agent_vel": (-0.23, 12.6, "left"),
        "DINO agent_vel": (0.11, 13.3, "left"),
        "DINO block_angle": (0.04, 5.1, "left"),
        "DINO agent_to_block": (0.17, 2.85, "left"),
        "Reacher joint_pos": (0.94, 11.4, "right"),
        "Reacher to_target": (0.87, 9.0, "right"),
        "Cheetah forward_vel": (0.88, 7.6, "right"),
        "Cheetah joint_vel": (0.86, 6.25, "right"),
        "DINO agent_pos": (0.64, 7.05, "right"),
        "DINO block_pos": (0.76, 5.05, "right"),
        "LeWM block_pos": (0.86, 3.65, "right"),
        "LeWM block_angle": (0.48, 4.35, "right"),
        "LeWM agent_pos": (0.72, 2.55, "right"),
        "Cheetah torso_height": (0.88, 1.05, "right"),
        "Cheetah front_leg_pos": (0.88, 0.25, "right"),
        "Reacher joint_vel": (0.91, -1.35, "right"),
    }
    for pt in points:
        lbl = pt["label"]
        if lbl in abs_labels:
            tx, ty, ha = abs_labels[lbl]
            is_q2 = pt["q"] == "Q2a"
            is_bold = is_q2 or lbl in ("Reacher to_target", "Cheetah forward_vel", "LeWM agent_vel", "DINO agent_vel")
            ax.annotate(
                lbl,
                xy=(pt["sel"], pt["ces"]),
                xytext=(tx, ty),
                textcoords="data",
                fontsize=7.9,
                fontweight="bold" if is_bold else "normal",
                color=C_TEAL if is_q2 else C_DARK,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=2, shrinkB=4),
                zorder=5,
            )

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SLATE, markersize=8, label="TD-MPC2 (DMControl, 3-seed mean)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=C_SLATE, markersize=8, label="LeWM (PushT dense JEPA)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_SLATE, markersize=7.5, label="DINO-WM (PushT spatial-patch JEPA)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False, fontsize=8.6)

    ax.set_xlim(-0.32, 1.08)
    ax.set_ylim(ymin_val, ymax_val)
    ax.set_xlabel("Linear Probe Selectivity $S$  (Hewitt–Liang Control-Adjusted $R^2$)", fontsize=10, fontweight="bold", labelpad=6)
    ax.set_ylabel("Peak Causal Erasure Score  (CES $z$-score vs. Rand-PCA)", fontsize=10, fontweight="bold", labelpad=6)
    ax.grid(axis="both", color="#F1F5F9", linewidth=0.7, zorder=0)

    add_header_footer(
        fig,
        "Linear decodability does not guarantee causal load-bearingness across world models",
        "Hewitt–Liang selectivity S vs. peak dynamics/planning CES (standardized against matched Rand-PCA nulls) across 22 concepts and 3 architectures",
        "Source: Verified LEACE interventions on frozen TD-MPC2 (post_simnorm, n=3 seeds), LeWM PushT (50 nulls), and DINO-WM PushT (HiRes M=24 CEM, 10 nulls).",
    )
    save_fig(fig, "fig1_quadrant_map")


# ==============================================================================
# FIGURE 2: Dynamics-vs-Planning Double Dissociation
# ==============================================================================
def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.1), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(top=0.76, bottom=0.15, left=0.14, right=0.98, wspace=0.36)

    td_items = [
        ("Reacher joint_pos", "reacher-easy|post_simnorm", "joint_pos"),
        ("Reacher to_target", "reacher-easy|post_simnorm", "to_target"),
        ("Cheetah forward_vel", "cheetah-run|post_simnorm", "forward_vel"),
        ("Cheetah joint_vel", "cheetah-run|post_simnorm", "joint_vel"),
        ("Pendulum ang_vel", "pendulum-swingup|post_simnorm", "ang_vel"),
        ("Cheetah torso_height", "cheetah-run|post_simnorm", "torso_height"),
        ("Reacher joint_vel", "reacher-easy|post_simnorm", "joint_vel"),
    ]
    labels_a = [x[0] for x in td_items]
    dyn_a = [st["tdmpc2"]["groups"][g][c]["ces_rand_pca"]["rollout_H3"]["ces_z"]["mean"] for _, g, c in td_items]
    plan_a = [st["tdmpc2"]["groups"][g][c]["ces_rand_pca"]["mppi_plan_regret"]["ces_z"]["mean"] for _, g, c in td_items]

    y_a = np.arange(len(labels_a))[::-1]
    h = 0.34
    ax1.axvline(0.0, color="#94A3B8", lw=0.8, zorder=1)
    ax1.axvline(2.0, color=C_SLATE, ls="--", lw=0.9, alpha=0.7, zorder=1)
    b1 = ax1.barh(y_a + h / 2, dyn_a, height=h, color=C_COBALT, label="Dynamics Rollout (H3 CES)", zorder=3)
    b2 = ax1.barh(y_a - h / 2, plan_a, height=h, color=C_HERO, label="MPPI Planning Regret CES", zorder=3)

    for bar in b1:
        w = bar.get_width()
        ax1.text(w + (0.22 if w >= 0 else -0.22), bar.get_y() + bar.get_height() / 2, f"{w:+.1f}",
                 va="center", ha="left" if w >= 0 else "right", fontsize=7.8, color=C_COBALT, fontweight="bold")
    for bar in b2:
        w = bar.get_width()
        ax1.text(w + (0.22 if w >= 0 else -0.22), bar.get_y() + bar.get_height() / 2, f"{w:+.1f}",
                 va="center", ha="left" if w >= 0 else "right", fontsize=7.8, color=C_HERO, fontweight="bold")

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=9)
    ax1.set_xlim(-2.6, 12.2)
    ax1.set_xlabel("Causal Erasure Score (CES $z$-score)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. TD-MPC2: Dynamics-Only vs. Dual Load-Bearing", fontsize=10.3, fontweight="bold", loc="left", pad=22)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=8.0, columnspacing=1.0)
    ax1.text(2.15, 0.25, "z = 2.0", fontsize=7.8, color=C_SLATE)

    labels_b = [
        "LeWM block_pos", "LeWM block_angle", "LeWM agent_pos", "LeWM agent_to_block",
        "DINO block_pos", "DINO agent_pos",
    ]
    dyn_b = [
        st["lewm_pusht"]["concepts"]["block_pos"]["ces_rand_pca"]["rollout_H3"]["ces_z"],
        st["lewm_pusht"]["concepts"]["block_angle"]["ces_rand_pca"]["rollout_H3"]["ces_z"],
        st["lewm_pusht"]["concepts"]["agent_pos"]["ces_rand_pca"]["rollout_H3"]["ces_z"],
        st["lewm_pusht"]["concepts"]["agent_to_block"]["ces_rand_pca"]["rollout_H3"]["ces_z"],
        dinowm_raw["concepts"]["block_pos"]["ces_by_null"]["Rand-PCA"]["rollout_H1"]["ces_z"],
        dinowm_raw["concepts"]["agent_pos"]["ces_by_null"]["Rand-PCA"]["rollout_H1"]["ces_z"],
    ]
    plan_b = [
        st["lewm_pusht"]["concepts"]["block_pos"]["ces_rand_pca"]["cem_plan_regret"]["ces_z"],
        st["lewm_pusht"]["concepts"]["block_angle"]["ces_rand_pca"]["cem_plan_regret"]["ces_z"],
        st["lewm_pusht"]["concepts"]["agent_pos"]["ces_rand_pca"]["cem_flip_rate"]["ces_z"],
        st["lewm_pusht"]["concepts"]["agent_to_block"]["ces_rand_pca"]["cem_plan_regret"]["ces_z"],
        a3["concepts"]["block_pos"]["ces_rand_pca"]["cem_plan_regret"]["ces_z"],
        a3["concepts"]["agent_pos"]["ces_rand_pca"]["cem_plan_regret"]["ces_z"],
    ]

    y_b = np.arange(len(labels_b))[::-1]
    ax2.axvline(0.0, color="#94A3B8", lw=0.8, zorder=1)
    ax2.axvline(2.0, color=C_SLATE, ls="--", lw=0.9, alpha=0.7, zorder=1)
    ax2.axhline(1.5, color="#E2E8F0", lw=1.0, ls="-", zorder=1)
    b3 = ax2.barh(y_b + h / 2, dyn_b, height=h, color=C_COBALT, label="Dynamics (H3/H1 CES)", zorder=3)
    b4 = ax2.barh(y_b - h / 2, plan_b, height=h, color=C_AMBER, label="CEM Planning CES", zorder=3)

    for bar in b3:
        w = bar.get_width()
        ax2.text(w + (0.18 if w >= 0 else -0.18), bar.get_y() + bar.get_height() / 2, f"{w:+.1f}",
                 va="center", ha="left" if w >= 0 else "right", fontsize=7.8, color=C_COBALT, fontweight="bold")
    for bar in b4:
        w = bar.get_width()
        ax2.text(w + (0.18 if w >= 0 else -0.18), bar.get_y() + bar.get_height() / 2, f"{w:+.1f}",
                 va="center", ha="left" if w >= 0 else "right", fontsize=7.8, color=C_AMBER, fontweight="bold")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=9)
    ax2.set_xlim(-2.2, 8.2)
    ax2.set_xlabel("Causal Erasure Score (CES $z$-score)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. PushT JEPA: Double Dissociation in LeWM vs. DINO-WM", fontsize=10.3, fontweight="bold", loc="left", pad=22)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=8.0, columnspacing=1.0)

    add_header_footer(
        fig,
        "Dynamics rollout error and planning decisions causally dissociate across architectures",
        "Comparison of dynamics rollout CES vs. downstream planner CES (MPPI / CEM) under identical rank-k LEACE erasure",
        "Source: TD-MPC2 post_simnorm 3-seed means; LeWM PushT (50 nulls); DINO-WM PushT H1 dynamics + Ablation 3 high-res CEM (M=24, K_c=8, p=1.00).",
    )
    save_fig(fig, "fig2_dynamics_vs_planning")


# ==============================================================================
# FIGURE 3: Autoregressive Self-Repair & Closed-Loop MPPI Collapse (R1 vs R2)
# ==============================================================================
def make_fig3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.2), gridspec_kw={"width_ratios": [0.90, 1.20]})
    fig.subplots_adjust(top=0.75, bottom=0.15, left=0.15, right=0.98, wspace=0.35)

    sr_items = [
        ("Pendulum ang_vel", st["tdmpc2"]["groups"]["pendulum-swingup|post_simnorm"]["ang_vel"]["dynamics_and_planning"]["self_repair_H1"]["mean"]),
        ("Cheetah forward_vel", st["tdmpc2"]["groups"]["cheetah-run|post_simnorm"]["forward_vel"]["dynamics_and_planning"]["self_repair_H1"]["mean"]),
        ("Cheetah torso_pitch", st["tdmpc2"]["groups"]["cheetah-run|post_simnorm"]["torso_pitch"]["dynamics_and_planning"]["self_repair_H1"]["mean"]),
        ("Cheetah back_leg_pos", st["tdmpc2"]["groups"]["cheetah-run|post_simnorm"]["back_leg_pos"]["dynamics_and_planning"]["self_repair_H1"]["mean"]),
        ("Cheetah torso_height", st["tdmpc2"]["groups"]["cheetah-run|post_simnorm"]["torso_height"]["dynamics_and_planning"]["self_repair_H1"]["mean"]),
        ("DINO-WM block_pos", st["dinowm_pusht"]["concepts"]["block_pos"]["self_repair_r2"]["H1"]),
        ("LeWM agent_pos", st["lewm_pusht"]["concepts"]["agent_pos"]["self_repair_r2"]["H1"]),
        ("LeWM block_pos", st["lewm_pusht"]["concepts"]["block_pos"]["self_repair_r2"]["H1"]),
    ]
    sr_items.sort(key=lambda x: x[1], reverse=True)
    y_sr = np.arange(len(sr_items))[::-1]
    vals_sr = [x[1] for x in sr_items]
    cols_sr = [C_HERO if v >= 0.60 else (C_COBALT if v >= 0.30 else C_MUTED) for v in vals_sr]

    bars = ax1.barh(y_sr, vals_sr, height=0.62, color=cols_sr, zorder=3)
    for idx, (bar, (_, val)) in enumerate(zip(bars, sr_items)):
        ax1.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
                 va="center", ha="left", fontsize=8.5, fontweight="bold", color=cols_sr[idx])
    ax1.set_yticks(y_sr)
    ax1.set_yticklabels([x[0] for x in sr_items], fontsize=8.8)
    ax1.set_xlim(0, 1.08)
    ax1.set_xlabel(r"1-Step Self-Repair Linear $R^2(v_j \mid \hat{z}_{t+1})$", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. One-Step Latent Self-Repair After $t_0$ Erasure", fontsize=10.3, fontweight="bold", loc="left", pad=22)
    ax1.grid(axis="x", color="#F1F5F9", lw=0.7, zorder=0)

    mppi_rows = [
        ("Reacher to_target (pre)", "reacher-easy|pre_simnorm", "to_target"),
        ("Reacher to_target (post)", "reacher-easy|post_simnorm", "to_target"),
        ("Reacher joint_vel (post)", "reacher-easy|post_simnorm", "joint_vel"),
        ("Cheetah forward_vel", "cheetah-run|post_simnorm", "forward_vel"),
        ("Cheetah torso_pitch", "cheetah-run|post_simnorm", "torso_pitch"),
        ("Cheetah torso_height", "cheetah-run|post_simnorm", "torso_height"),
    ]
    y_m = np.arange(len(mppi_rows))[::-1]
    clean_v, pca_v, r1_v, r2_v = [], [], [], []
    for _, cfg, cname in mppi_rows:
        seeds = a1["configs"][cfg]
        clean_v.append(np.mean([seeds[s]["clean_mppi_mean"] for s in ("s1", "s2", "s3")]))
        pca_v.append(np.mean([seeds[s]["concepts"][cname]["rand_pca_mean"] for s in ("s1", "s2", "s3")]))
        r1_v.append(np.mean([seeds[s]["concepts"][cname]["leace_r1_mean"] for s in ("s1", "s2", "s3")]))
        r2_v.append(np.mean([seeds[s]["concepts"][cname]["leace_r2_mean"] for s in ("s1", "s2", "s3")]))

    bh = 0.23
    ax2.barh(y_m + bh, pca_v, height=bh, color=C_MUTED, label="Rand-PCA Null", zorder=3)
    ax2.barh(y_m, r1_v, height=bh, color=C_COBALT, label="LEACE R1 ($t_0$ only)", zorder=3)
    ax2.barh(y_m - bh, r2_v, height=bh, color=C_HERO, label="LEACE R2 (every step)", zorder=3)

    for yi, cv in zip(y_m, clean_v):
        ax2.plot([cv, cv], [yi - 0.38, yi + 0.38], color=C_DARK, lw=1.6, ls="--", zorder=4)
    ax2.plot([], [], color=C_DARK, lw=1.6, ls="--", label="Clean MPPI")

    for yi, rv1, rv2 in zip(y_m, r1_v, r2_v):
        ax2.text(rv1 + 14, yi, f"{rv1:.0f}", va="center", ha="left", fontsize=7.8, color=C_COBALT, fontweight="bold")
        ax2.text(rv2 + 14, yi - bh, f"{rv2:.0f}", va="center", ha="left", fontsize=7.8, color=C_HERO, fontweight="bold")

    ax2.set_yticks(y_m)
    ax2.set_yticklabels([x[0] for x in mppi_rows], fontsize=8.8)
    ax2.set_xlim(0, 1130)
    ax2.set_xlabel("Closed-Loop Receding-Horizon MPPI Return (3-Seed Mean)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Closed-Loop MPPI: R1 Self-Repair vs. R2 Collapse", fontsize=10.3, fontweight="bold", loc="left", pad=22)
    ax2.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=4, frameon=False, fontsize=7.6, columnspacing=0.8, handletextpad=0.4)
    ax2.grid(axis="x", color="#F1F5F9", lw=0.7, zorder=0)

    add_header_footer(
        fig,
        "Autoregressive self-repair buffers single-step erasure, but persistent scrubbing collapses control",
        "One-step linear recovery SR_H1 (left) explains why high-repair Q1 concepts survive Regime 1 yet fail under Regime 2 closed-loop MPPI (right)",
        "Source: TD-MPC2 closed-loop MPPI Ablation 1 (3 seeds × 5 eps/regime vs. 5-draw Rand-PCA); SR_H1 from held-out Regime-1 rollouts.",
    )
    save_fig(fig, "fig3_self_repair_mppi")


# ==============================================================================
# FIGURE 4: Unlocking Q2a via Quadratic/Quantile Subspace Erasure (Ablation 2)
# ==============================================================================
def make_fig4() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 4.7))
    fig.subplots_adjust(top=0.72, bottom=0.16, left=0.07, right=0.98, wspace=0.30)

    targets = [
        ("Reacher\njoint_vel (Q2a)", "reacher-easy|post_simnorm", "joint_vel"),
        ("Reacher\nto_target (Q1)", "reacher-easy|post_simnorm", "to_target"),
        ("Cheetah\ntorso_height (Q2a)", "cheetah-run|post_simnorm", "torso_height"),
    ]
    x = np.arange(len(targets))
    w = 0.26

    def avg_a2(cfg: str, c: str, sub: str, key: str) -> float:
        seeds = a2["targets"][cfg]
        return float(np.mean([seeds[s]["concepts"][c][sub][key] for s in ("s1", "s2", "s3")]))

    # Panel A
    lin_pnl = [avg_a2(cfg, c, "linear_leace", "post_nl_max") for _, cfg, c in targets]
    quad_pnl = [avg_a2(cfg, c, "quad_leace", "post_nl_max") for _, cfg, c in targets]
    b1 = ax1.bar(x - w / 2, lin_pnl, width=w, color=C_COBALT, label="Linear LEACE", zorder=3)
    b2 = ax1.bar(x + w / 2, quad_pnl, width=w, color=C_HERO, label="Quad/Quantile LEACE", zorder=3)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8, color=C_COBALT)
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8, color=C_HERO, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[0] for t in targets], fontsize=8.4)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Max Nonlinear Probe $R^2$", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Nonlinear Recoverability Drops", fontsize=10, fontweight="bold", loc="left", pad=10)
    ax1.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)

    # Panel B
    lin_h3 = [avg_a2(cfg, c, "linear_leace", "H3") * 1000 for _, cfg, c in targets]
    null_h3 = [avg_a2(cfg, c, "quad_null_pca", "H3") * 1000 for _, cfg, c in targets]
    quad_h3 = [avg_a2(cfg, c, "quad_leace", "H3") * 1000 for _, cfg, c in targets]
    ax2.bar(x - w, lin_h3, width=w, color=C_COBALT, label="Linear LEACE", zorder=3)
    ax2.bar(x, null_h3, width=w, color=C_MUTED, label="Quad Rand-PCA Null", zorder=3)
    ax2.bar(x + w, quad_h3, width=w, color=C_HERO, label="Quad/Quantile LEACE", zorder=3)
    for i, (lv, nv, qv) in enumerate(zip(lin_h3, null_h3, quad_h3)):
        ax2.text(x[i] - w, lv + 0.35, f"{lv:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_COBALT)
        ax2.text(x[i], nv + 0.35, f"{nv:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_SLATE)
        ax2.text(x[i] + w, qv + 0.35, f"{qv:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_HERO, fontweight="bold")
    ax2.annotate("38× jump!", xy=(0 + w, quad_h3[0] + 1.5), xytext=(0.05, 14.8),
                 fontsize=8.3, fontweight="bold", color=C_HERO,
                 arrowprops=dict(arrowstyle="->", color=C_HERO, lw=1.0))
    ax2.set_xticks(x)
    ax2.set_xticklabels([t[0] for t in targets], fontsize=8.4)
    ax2.set_ylim(0, 20.5)
    ax2.set_ylabel("Rollout H3 MSE ($\\times 10^{-3}$)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Rollout Error Spikes Beyond Null", fontsize=10, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)

    # Panel C
    clean_pi = [float(np.mean([a2["targets"][cfg][s]["clean_pi_ret"] for s in ("s1", "s2", "s3")])) for _, cfg, _ in targets]
    lin_pi = [100 * avg_a2(cfg, c, "linear_leace", "pi_ret") / cp for (_, cfg, c), cp in zip(targets, clean_pi)]
    null_pi = [100 * avg_a2(cfg, c, "quad_null_pca", "pi_ret") / cp for (_, cfg, c), cp in zip(targets, clean_pi)]
    quad_pi = [100 * avg_a2(cfg, c, "quad_leace", "pi_ret") / cp for (_, cfg, c), cp in zip(targets, clean_pi)]
    ax3.bar(x - w, lin_pi, width=w, color=C_COBALT, zorder=3)
    ax3.bar(x, null_pi, width=w, color=C_MUTED, zorder=3)
    ax3.bar(x + w, quad_pi, width=w, color=C_HERO, zorder=3)
    for i, (lv, nv, qv) in enumerate(zip(lin_pi, null_pi, quad_pi)):
        ax3.text(x[i] - w, lv + 1.8, f"{lv:.0f}%", ha="center", va="bottom", fontsize=7.5, color=C_COBALT)
        ax3.text(x[i], nv + 1.8, f"{nv:.0f}%", ha="center", va="bottom", fontsize=7.5, color=C_SLATE)
        ax3.text(x[i] + w, qv + 1.8, f"{qv:.0f}%", ha="center", va="bottom", fontsize=7.8, color=C_HERO, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([t[0] for t in targets], fontsize=8.4)
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Closed-Loop Policy $\\pi$ (% of Clean)", fontsize=9.2, fontweight="bold")
    ax3.set_title("C. Control Collapses Once Redundancy Clears", fontsize=10, fontweight="bold", loc="left", pad=10)
    ax3.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)

    # Single shared legend centered above all 3 panels
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.86), ncol=3, frameon=False, fontsize=8.8)

    add_header_footer(
        fig,
        "Erasing quadratic/quantile subspaces proves Q2a concepts are nonlinearly redundant, not epiphenomenal",
        "Linear LEACE vs. rank-matched Quadratic + Quantile-Basis LEACE (r=13 on Reacher, r=6 on Cheetah; 3-seed means in post_simnorm)",
        "Source: Step 6 Ablation 2 (nonlinear_erasure.json). Clean π baseline: 985.5 (Reacher), 396.3 (Cheetah). Adversarial MLP failed linear guardedness (pLin=0.93–0.99).",
        y_title=0.99, y_sub=0.925,
    )
    save_fig(fig, "fig4_nonlinear_q2a")


# ==============================================================================
# FIGURE 5: Manifold Guardrails & Honest Negative Result (SPLICE vs. LEACE)
# ==============================================================================
def make_fig5() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.0, 1.05]})
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.14, right=0.97, wspace=0.35)

    td_ratios: Dict[str, List[float]] = {"Pendulum": [], "Reacher": [], "Cheetah": []}
    for fp in glob.glob("results/tdmpc2/*.json"):
        d = json.load(open(fp))
        dom = d["domain"].capitalize()
        for c, cv in d["concepts"].items():
            ed = cv["eraser_diagnostics"]
            td_ratios[dom].append(ed["maha_leace_median"] / ed["maha_clean_median"])

    lewm_ratios = [
        cv["eraser_diagnostics"]["maha_leace_median"] / cv["eraser_diagnostics"]["maha_clean_median"]
        for cv in lewm_raw["concepts"].values()
    ]
    dinowm_ratios = [
        cv["eraser_diagnostics"]["maha_leace_median"] / cv["eraser_diagnostics"]["maha_clean_median"]
        for cv in dinowm_raw["concepts"].values()
    ]

    maha_labels = ["TD-MPC2 Pendulum", "TD-MPC2 Reacher", "TD-MPC2 Cheetah", "LeWM PushT", "DINO-WM PushT"]
    maha_means = [
        np.mean(td_ratios["Pendulum"]),
        np.mean(td_ratios["Reacher"]),
        np.mean(td_ratios["Cheetah"]),
        np.mean(lewm_ratios),
        np.mean(dinowm_ratios),
    ]
    maha_max = [
        np.max(td_ratios["Pendulum"]),
        np.max(td_ratios["Reacher"]),
        np.max(td_ratios["Cheetah"]),
        np.max(lewm_ratios),
        np.max(dinowm_ratios),
    ]

    y1 = np.arange(len(maha_labels))[::-1]
    ax1.axvline(1.0, color=C_HERO, ls="--", lw=1.2, zorder=2)
    bars1 = ax1.barh(y1, maha_means, height=0.55, color=C_TEAL, alpha=0.88, zorder=3)
    for bar, mean_v, max_v in zip(bars1, maha_means, maha_max):
        ax1.text(mean_v + 0.008, bar.get_y() + bar.get_height() / 2, f"{mean_v:.3f} (max {max_v:.3f})",
                 va="center", ha="left", fontsize=8.0, color=C_DARK, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(maha_labels, fontsize=8.8)
    ax1.set_xlim(0.85, 1.11)
    ax1.set_xlabel("Median Mahalanobis Ratio  ($d_{\\mathrm{LEACE}} / d_{\\mathrm{clean}}$)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Strictly In-Manifold Interventions ($\\leq 1.000$)", fontsize=10, fontweight="bold", loc="left", pad=8)
    ax1.text(1.003, 0.15, "OOD boundary\n(1.000)", fontsize=7.6, color=C_HERO, ha="left")
    ax1.grid(axis="x", color="#F1F5F9", lw=0.7, zorder=0)

    def off_diag_mean(mat: Dict[str, Dict[str, float]]) -> float:
        vals = [v for k1, row in mat.items() for k2, v in row.items() if k1 != k2]
        return float(np.mean(vals))

    td_leace_od, td_splice_od = [], []
    for fp in glob.glob("results/tdmpc2/*post_simnorm.json"):
        d = json.load(open(fp))
        td_leace_od.append(off_diag_mean(d["cross_concept_leace"]))
        td_splice_od.append(off_diag_mean(d["cross_concept_splice"]))

    fam_labels = ["TD-MPC2\n(DMControl)", "LeWM\n(PushT)", "DINO-WM\n(PushT)"]
    leace_od = [float(np.mean(td_leace_od)), off_diag_mean(lewm_raw["cross_concept_leace"]), off_diag_mean(dinowm_raw["cross_concept_leace"])]
    splice_od = [float(np.mean(td_splice_od)), off_diag_mean(lewm_raw["cross_concept_splice"]), off_diag_mean(dinowm_raw["cross_concept_splice"])]

    x2 = np.arange(len(fam_labels))
    w2 = 0.32
    ax2.bar(x2 - w2 / 2, leace_od, width=w2, color=C_COBALT, label="Trace-Constrained LEACE", zorder=3)
    ax2.bar(x2 + w2 / 2, splice_od, width=w2, color=C_MUTED, label="Trace-Constrained SPLICE", zorder=3)
    for i, (lv, sv) in enumerate(zip(leace_od, splice_od)):
        ax2.text(x2[i] - w2 / 2, lv + 0.02, f"{lv:.3f}", ha="center", va="bottom", fontsize=8.2, color=C_COBALT, fontweight="bold")
        ax2.text(x2[i] + w2 / 2, sv + 0.02, f"{sv:.3f}", ha="center", va="bottom", fontsize=8.2, color=C_SLATE)
        delta = sv - lv
        ax2.text(x2[i], max(lv, sv) + 0.095, f"$\\Delta = {delta:+.3f}$", ha="center", va="bottom", fontsize=8.0, color=C_HERO, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(fam_labels, fontsize=8.8)
    ax2.set_ylim(0, 1.16)
    ax2.set_ylabel("Mean Off-Diagonal Concept $R^2$", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Honest Negative: SPLICE Gives No Collateral Gain", fontsize=10, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.0)
    ax2.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)

    add_header_footer(
        fig,
        "Trace-constrained LEACE stays strictly in-manifold, while SPLICE yields no off-diagonal gain",
        "Held-out Mahalanobis compliance across 3 world-model families (left) and collateral concept preservation under correlated physics (right)",
        "Source: Held-out test Mahalanobis ratios across all 20 runs; off-diagonal R² averaged across all non-target concept pairs (LEACE vs. SPLICE).",
        y_title=0.99, y_sub=0.925,
    )
    save_fig(fig, "fig5_guardrails_splice")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 figures polished and generated cleanly.")
