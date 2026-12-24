# Decodable $\neq$ Load-Bearing: Closed-Form Concept Erasure of Physical State Subspaces in Action-Conditioned Latent World Models

**Vaibhaav Tiwari** · Independent Researcher · `vaibhaavtiwari@gmail.com`  
*Target Venue:* [ICWM 2027](https://icwm.cc/) · *Compute:* CPU-Only Laptop Reproducible (24 GB MacBook Air, Zero GPUs) · *License:* [MIT](LICENSE)

> **TL;DR:** Linear probing cannot certify whether an action-conditioned world model *actually relies on* a physical state variable for dynamics or planning—and conversely, applying oblique concept erasure to non-decodable variables ($S < 0.20$) triggers finite-sample false positives unless guarded by negative controls. Using closed-form, covariance-contracting **LEACE** calibrated against eigenvalue-band **Rand-PCA** nulls across **TD-MPC2**, **LeWM**, and **DINO-WM** (22 physical concepts, 20 main runs, 3 targeted ablations, and verification diagnostics—100% reproducible on a single 24 GB laptop with zero GPUs), we expose linearly inert concepts (**Q2a**), finite-sample **Q3** artifacts, a **dynamics–planning double dissociation**, **autoregressive latent self-repair**, and exact geometric limits of auxiliary-preserving **SPLINCE**.

**Manuscripts included in `paper/`:**
- **ICWM 2027 9-page-main-text version:** [`paper/ICWM_2027_Decodable_Neq_Load_Bearing_9p.pdf`](paper/ICWM_2027_Decodable_Neq_Load_Bearing_9p.pdf) ([`main_icwm_9p.tex`](paper/main_icwm_9p.tex)) — Pages 1–9 main text, Page 10 References, Pages 11–12 Appendices.
- **Extended 13-page draft (archived):** [`paper/ICWM_2027_Decodable_Neq_Load_Bearing.pdf`](paper/ICWM_2027_Decodable_Neq_Load_Bearing.pdf) ([`main.tex`](paper/main.tex)).

---

## Why This Matters

Modern latent world models—**TD-MPC2** (reward-supervised SimNorm latents), **LeWorldModel / LeWM** (dense visual JEPA), and **DINO-WM** (spatial-patch visual JEPA)—plan inside abstract latent spaces without pixel reconstruction. Current interpretability audits rely heavily on **linear probes** ($R^2$), implicitly assuming that if a simulator variable $v_t$ can be decoded linearly from $z_t$, the world model relies on it.

We establish two complementary guardrails:
1. **High decodability $\not\Rightarrow$ linear load-bearingness (Q2a):** `reacher-easy` `joint_vel` ($R^2 = 0.955$) and `cheetah-run` `torso_height` ($R^2 = 0.962$) show null-level causal degradation under linear LEACE across dynamics, planning, value heads, and donor-recipient interchange ($Q_\rho \le 0.046$), while retaining high nonlinear recoverability ($p_{\text{NL}} = 0.777\text{--}0.960$).
2. **Low decodability ($S < 0.20$) invalidates oblique erasure (Q3 Negative Controls):** On PushT, non-decodable `agent_vel` ($R^2 = -0.251$ in LeWM) triggers huge apparent CEM planning regret ($\mathrm{CES} = +13.83$). However, our negative controls (**i.i.d. Gaussian noise** $v_{\text{iid}} \sim \mathcal{N}(0, I_2)$: Regret $\mathrm{CES} = +13.44, p = 1.00$; **trajectory-permuted `agent_vel`**: H3 $\mathrm{CES} = +19.73, p = 1.00$) prove that when $S \approx 0$, finite-sample cross-covariance $\hat{\Sigma}_{zv}$ aligns spuriously with high-variance top principal components ($\cos(\text{top-3 PCs}) = 0.640\text{--}0.852$). Thus, **$S \ge 0.20$ is a mandatory precondition** before interpreting LEACE causal scores.

---

## Auditing Pipeline

```mermaid
flowchart LR
    A["Frozen World Model<br/>TD-MPC2 / LeWM / DINO-WM"] --> B["Linear Selectivity S(v)<br/>& Nonlinear p_NL(v)"]
    A --> C["Exact LEACE Erasure<br/>(Loewner-Contracting)"]
    A --> D["Eigenvalue-Band<br/>Rand-PCA Nulls & Neg. Controls"]
    C --> E["Two-Regime Rollouts<br/>R1 (t0) vs. R2 (every step)"]
    D --> E
    E --> F["5 Causal Pathways<br/>Dyn · R/Q · Interchange · MPPI & CEM"]
    B --> G["4-Quadrant Map<br/>Q1 · Q2a · Q3 Flag · Q4"]
    F --> G
```

**Why `Rand-PCA` nulls are mandatory:** Learned world-model latents have highly anisotropic eigenspectra. Naive isotropic random rank-$k$ nulls (`Rand-Rank`) sit in low-variance noise directions and inflate $z$-scores by $10\times$ to $1000\times$ (e.g., $+155.7$ on linearly inert `torso_height`). All primary **Causal Erasure Scores (CES)** in this repository are standardized against **eigenvalue-band `Rand-PCA` nulls** matching LEACE's training distortion MSE up to the orthogonal contraction cap ($s \le 1$), corroborated by null-free donor-recipient interchange.

---

## Walkthrough of Key Findings

### 1. The Decodability–Causality Map (22 Concepts, 3 Architectures)

<p align="center">
  <img src="figures/fig1_quadrant_map.png" alt="Figure 1: Decodability vs. Causality Map across 22 concepts" width="90%">
</p>

Crossing Hewitt–Liang linear selectivity $S(v)$ against peak dynamics/planning $\mathrm{CES}(v)$ (with formal Q1 criterion $\mathrm{CES} \ge 2.0 \land p_{\text{exceeds}} \ge 0.95$) partitions all 22 physical concepts into four diagnostic regimes:
- **Q1 (Load-Bearing Linear):** High selectivity and strong causal impact across dynamics, value heads, planning, and donor-recipient interchange (e.g., `cheetah-run` `forward_vel` $Q_\rho=+0.764$, `torso_pitch` $Q_\rho=+0.661$; `reacher-easy` `to_target`; LeWM/DINO-WM `block_pos`, `agent_pos`).
- **Q2a (Linearly Inert, High $p_{\text{NL}}$):** Near-ceiling linear $R^2 > 0.95$, yet null-level causal impact under linear LEACE (`reacher-easy` `joint_vel`, `cheetah-run` `torso_height`, `front_leg_pos`).
- **Q3 (Non-Decodable Flag):** Low-selectivity PushT concepts ($S < 0.20$) exposed by i.i.d. noise and permutation negative controls as finite-sample oblique-projection overlap with top PCs.

---

### 2. Dynamics–Planning Double Dissociation Across Architectures

<p align="center">
  <img src="figures/fig2_dynamics_vs_planning.png" alt="Figure 2: Dynamics vs. Planning Double Dissociation" width="90%">
</p>

Auditing forward dynamics rollouts and downstream planning separately reveals sharp structural dissociations:
- **TD-MPC2:** Erasing `reacher-easy` `joint_pos` produces the largest dynamics rollout error in TD-MPC2 ($\mathrm{CES}_{\text{H3}} = +10.58$, $p = 1.00$) with **zero** MPPI planning regret ($+0.01$), whereas `to_target` and `forward_vel` are dual load-bearing.
- **Dense-Latent LeWM vs. Spatial-Patch DINO-WM (PushT official checkpoints):** In dense-latent **LeWM**, block state (`block_pos`, `block_angle`) drives forward dynamics ($\mathrm{CES}_{\text{H3}} = +4.21, +3.63$) without disrupting CEM planning (Regret $+0.50, +0.77$; Flip $+1.09, +0.77$), while agent geometry (`agent_pos`, `agent_to_block`) drives CEM planning (Flip $+3.05, +2.32$; Regret $+3.26$) without disrupting dynamics ($-0.64, -0.97$). In spatial-patch **DINO-WM** (Ablation 3 high-resolution CEM, $M=24, K_c=8$, $p=1.00$ across all 5/5 concepts), this double dissociation disappears—both object and agent positions are jointly load-bearing across dynamics and planning.

---

### 3. Autoregressive Latent Self-Repair & Closed-Loop MPPI Collapse

<p align="center">
  <img src="figures/fig3_self_repair_mppi.png" alt="Figure 3: Autoregressive Latent Self-Repair and Closed-Loop MPPI" width="90%">
</p>

After LEACE drives linear decodability to $R^2 \le 0$ at $t_0$, a **single step** of the frozen dynamics model linearly regenerates $v_{t_0}$ up to $\mathrm{SR}_{H1} = 0.915$ (`pendulum-swingup` `ang_vel`; $0.952$ in `pre_simnorm`), $0.744$ (`cheetah-run` `forward_vel`), and $0.635$ (`torso_pitch`). Full closed-loop receding-horizon MPPI inside MuJoCo (Ablation 1, calibrated against regime-matched R1 and R2 `Rand-PCA` nulls) confirms that **Regime 1** ($t_0$-only erasure) is buffered on high-repair concepts (`torso_pitch`: $906.1 \to 600.2$), whereas **Regime 2** (persistent every-step scrubbing) defeats single-step survival—most sharply against matched nulls on `reacher-easy` `to_target` ($987.4 \to 51.3$, $\mathrm{CES} = +14.53, p = 1.00$) and open-loop `pendulum-swingup` `ang_vel` ($0.17 \to 0.46$), while on `cheetah-run` compounding every-step drift degrades both `torso_pitch` ($158.4$) and Null R2 ($276.5$), leaving Q2a `torso_height` strictly above null ($529.4$ vs. $306.7$, $\mathrm{CES} = -0.76$).

---

### 4. Nonlinear Basis Erasure & Collateral Diagnostics (Ablation 2)

<p align="center">
  <img src="figures/fig4_nonlinear_q2a.png" alt="Figure 4: Quadratic/Quantile-Basis LEACE on Q2a concepts" width="90%">
</p>

Expanding linear LEACE to a closed-form degree-2 polynomial + 4-quantile feature basis (exact rank $r=6$ for 1D Cheetah, $r=13$ for 2D Reacher; no cubic terms) unlocks dramatic causal spikes on linearly inert Q2a concepts—while our collateral audit reveals an important caveat:
- On **`reacher-easy` `joint_vel`** ($r=13$): nonlinear recoverability drops $0.770 \to 0.455$, H3 rollout MSE spikes **$38\times$** ($0.0002 \to 0.0076$, $5\times$ above rank-13 `Rand-PCA` null $0.0015$), and policy prior $\pi_\theta$ return collapses $878.7 \to 378.9$ (null $725.5$). **Collateral check:** rank-13 erasure also degrades coupled Q1 concepts `joint_pos` ($R^2: 0.962 \to -1.289$) and `to_target` ($0.945 \to 0.167$), and rank-6 `torso_height` erasure reduces `torso_pitch` ($0.865 \to 0.514$), motivating collateral cross-concept reporting for all nonlinear erasure methods.
- **Honest negative on Adversarial MLP erasure:** Gradient-based minimax MLP erasure fails linear guardedness ($p_{\text{Lin}} = 0.955$ on Reacher, $0.990$ on Cheetah), whereas closed-form Quad/Quant LEACE guarantees $p_{\text{Lin}} = 0.000$.

---

### 5. Out-of-Sample Geometry & Exact SPLINCE Theory (Propositions 1–2)

<p align="center">
  <img src="figures/fig5_guardrails_splice.png" alt="Figure 5: Out-of-Sample Mahalanobis Geometry and SPLINCE Negative Result" width="90%">
</p>

- **Proposition 1 (Loewner Contraction & Out-of-Sample Geometry):** Exact LEACE inherently satisfies $P_{\text{LEACE}} \Sigma_{zz} P_{\text{LEACE}}^\top = \Sigma_{zz} - S_+ \Pi_U S_+ \preceq \Sigma_{zz}$ identically, whereas SPLINCE's non-symmetric whitened operator inflates covariance trace ($\|I-B\|_2 = 1/\sin\theta > 1$). Evaluated genuinely out-of-sample under test covariance $\Sigma_{zz,\text{test}}$, LEACE stays near $1.00\text{--}1.29$ on Cheetah ($1.001$), Pendulum ($1.011$), and LeWM ($1.291$), while unconstrained SPLINCE inflates OOS Mahalanobis distance further on every coupled task ($1.006$, $1.368$, and $5.710$ vs. $5.098$ on Reacher).
- **Proposition 2 (Honest Negative on SPLINCE, Holstege et al., NeurIPS 2025):** Under correlated physics, unconstrained SPLINCE strictly worsens frozen clean-readout excess MSE by $1/\sin^2\theta$ relative to LEACE—explaining our empirical negative under **frozen clean ridge probes**: TD-MPC2 Cheetah ($0.852$ constrained / $0.791$ unconstrained vs. $0.894$ LEACE, $\Delta = -0.042$), TD-MPC2 Reacher ($0.803$ vs. $0.834$, $\Delta = -0.030$, pure $\alpha=1.000$), and LeWM PushT ($0.104$ constrained / $0.019$ unconstrained vs. $0.236$ LEACE, $\Delta = -0.131$).

---

## Repository Structure

```text
icwm-leace-wm/
├── src/
│   ├── erasure.py                         # Upper-bound trace-constrained LEACE, SPLINCE, Rand-PCA nulls, interchange
│   ├── probing.py                         # Hewitt-Liang selectivity S(v), p_NL, frozen & refitted preservation
│   ├── stats.py                           # CES z-score, non-parametric p_exceeds, Mahalanobis manifold guardrails
│   └── models/
│       ├── tdmpc2.py                      # Frozen TD-MPC2 wrapper (pre/post SimNorm, rollouts, MPPI)
│       ├── lewm.py                        # Frozen LeWM dense visual JEPA wrapper (PushT)
│       └── dinowm.py                      # Frozen DINO-WM spatial-patch JEPA wrapper (with exact SDPA speedup)
├── scripts/
│   ├── download_tdmpc2.py                 # Download official 5M TD-MPC2 checkpoints (seeds 1-3)
│   ├── download_lewm.py                   # Download frozen LeWM PushT checkpoint
│   ├── download_dinowm.py                 # Download frozen DINO-WM PushT checkpoint
│   ├── run_tdmpc2_experiments.py          # 18 TD-MPC2 runs (3 tasks x 3 seeds x pre/post SimNorm)
│   ├── run_lewm_experiments.py            # LeWM PushT audit (5 concepts, M=50 nulls)
│   ├── run_dinowm_experiments.py          # DINO-WM PushT audit (5 concepts)
│   ├── run_ablation_mppi_cl.py            # Ablation 1: Closed-loop MPPI with regime-matched R1 & R2 nulls
│   ├── run_ablation_nonlinear_erasure.py  # Ablation 2: Quad/Quant LEACE vs. Adversarial MLP
│   ├── run_ablation_dinowm_cem_hires.py   # Ablation 3: High-res DINO-WM CEM (M=24, Kc=8, 10 nulls)
│   ├── run_audit_diagnostics.py           # Post-audit diagnostics (Q3 neg controls, frozen SPLINCE, collateral)
│   ├── aggregate_results.py               # Build results/summary_tables.json
│   └── generate_figures.py                # Generate all 5 publication figures (PDF + 300-DPI PNG)
├── results/                               # Committed verified JSON outputs for all 20 main runs + ablations
├── figures/                               # All 5 publication figures (.pdf and 300-DPI .png)
├── paper/
│   ├── main_icwm_9p.tex                   # ICWM 2027 9-page-main-text LaTeX source
│   ├── ICWM_2027_Decodable_Neq_Load_Bearing_9p.pdf
│   ├── main.tex                           # Extended 13-page draft (archived)
│   ├── ICWM_2027_Decodable_Neq_Load_Bearing.pdf
│   └── references.bib
├── tests/
│   └── test_erasure.py                    # Unit tests verifying exact guardedness, trace constraint, SPLINCE, nulls
├── pyproject.toml
├── requirements.txt
├── CITATION.bib
└── LICENSE
```

---

## Quickstart & Full Reproducibility

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 30-Second Verification (Zero Downloads Required)

```bash
# Verify LEACE exact guardedness, upper-bound trace constraint, SPLINCE, and Rand-PCA nulls
pytest -v

# Regenerate all 5 publication figures (PDF + 300-DPI PNG) from committed results/
python scripts/generate_figures.py
```

### 3. Reproducing All Experiments from Scratch (CPU-Only Laptop)

```bash
export MUJOCO_GL=disabled
export SDL_VIDEODRIVER=dummy

# Step A: Download frozen pretrained checkpoints (~828 MB into data/, gitignored)
python scripts/download_tdmpc2.py
python scripts/download_lewm.py
python scripts/download_dinowm.py

# Step B: Main 20-run benchmark
python scripts/run_tdmpc2_experiments.py
python scripts/run_lewm_experiments.py
python scripts/run_dinowm_experiments.py

# Step C: Targeted ablations & verification diagnostics
python scripts/run_ablation_mppi_cl.py
python scripts/run_ablation_nonlinear_erasure.py
python scripts/run_ablation_dinowm_cem_hires.py
python scripts/run_audit_diagnostics.py

# Step D: Aggregate tables and regenerate figures
python scripts/aggregate_results.py
python scripts/generate_figures.py
```

---

## Citation

```bibtex
@inproceedings{tiwari2027decodable,
  title     = {Decodable $\neq$ Load-Bearing: Closed-Form Concept Erasure of Physical State Subspaces in Action-Conditioned Latent World Models},
  author    = {Tiwari, Vaibhaav},
  booktitle = {International Conference on World Models (ICWM)},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE).
