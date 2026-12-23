# Decodable $\neq$ Load-Bearing: Closed-Form Concept Erasure of Physical State Subspaces in Action-Conditioned Latent World Models

**Vaibhaav Tiwari** · Independent Researcher · `vaibhaavtiwari@gmail.com`  
*Target Venue:* [ICWM 2027](https://icwm.cc/) · *Compute:* CPU-Only Laptop Reproducible (24 GB MacBook Air, Zero GPUs) · *License:* [MIT](LICENSE)

> **TL;DR:** Linear probing cannot tell whether an action-conditioned world model *actually uses* a physical state variable for dynamics or planning. Using closed-form, trace-constrained **LEACE** calibrated against variance-matched **Rand-PCA** nulls across **TD-MPC2**, **LeWM**, and **DINO-WM** (22 physical concepts, 20 main runs, 3 targeted ablations—100% reproducible on a single 24 GB laptop with zero GPUs), we expose linearly inert yet nonlinearly redundant concepts (**Q2a**), non-decodable yet high-leverage geometric directions (**Q3**), an architectural **dynamics–planning double dissociation**, and **autoregressive latent self-repair**.

**Manuscripts included in `paper/`:**
- **ICWM 2027 9-page-main-text version:** [`paper/ICWM_2027_Decodable_Neq_Load_Bearing_9p.pdf`](paper/ICWM_2027_Decodable_Neq_Load_Bearing_9p.pdf) ([`main_icwm_9p.tex`](paper/main_icwm_9p.tex)) — Pages 1–9 main text, Page 10 References, Pages 11–12 Appendices.
- **Extended 13-page draft (archived):** [`paper/ICWM_2027_Decodable_Neq_Load_Bearing.pdf`](paper/ICWM_2027_Decodable_Neq_Load_Bearing.pdf) ([`main.tex`](paper/main.tex)).

---

## Why This Matters

Modern latent world models—**TD-MPC2** (reward-supervised SimNorm latents), **LeWM** (dense visual JEPA), and **DINO-WM** (spatial-patch visual JEPA)—plan inside abstract latent spaces without pixel reconstruction. Current interpretability audits rely almost exclusively on **linear probes** ($R^2$), implicitly assuming that if a simulator variable $v_t$ can be decoded linearly from $z_t$, the world model relies on it.

We show this assumption breaks in **both directions**:
1. **High decodability $\not\Rightarrow$ linear load-bearingness:** `reacher-easy` `joint_vel` ($R^2 = 0.955$) and `cheetah-run` `torso_height` ($R^2 = 0.962$) show zero causal degradation under linear LEACE across all five pathways—yet expanding erasure to quadratic/quantile features triggers a **$38\times$ rollout error spike** and policy collapse ($878.7 \to 378.9$), proving they are **nonlinearly redundant**, not epiphenomenal.
2. **Low decodability $\not\Rightarrow$ causal irrelevance:** `agent_vel` in PushT has near-zero linear probe $R^2$ ($-0.251$ in LeWM; $+0.074$ in DINO-WM), yet erasing its empirical cross-covariance direction produces the **largest CEM planning regret shift in both visual JEPAs** ($\mathrm{CES} = +13.83$ in LeWM, $+13.27$ in DINO-WM, $p = 1.00$).

---

## Auditing Pipeline

```mermaid
flowchart LR
    A["Frozen World Model<br/>(TD-MPC2 / LeWM / DINO-WM)"] --> B["Hewitt-Liang Selectivity S(v)<br/>& Post-Erasure p_NL(v)"]
    A --> C["Trace-Constrained LEACE<br/>P_LEACE + Trace Rescaling"]
    A --> D["Variance-Matched Nulls<br/>Rand-PCA (M=50 / 10 draws)"]
    C --> E["Two-Regime Rollouts<br/>R1 (t0-only) vs. R2 (every-step)"]
    D --> E
    E --> F["5 Causal Pathways<br/>Dynamics H1/H3 · R/Q · Open/Closed-Loop MPPI & CEM"]
    B --> G["4-Quadrant Taxonomy<br/>Q1 · Q2a · Q3 · Q4"]
    F --> G
```

**Why `Rand-PCA` nulls are mandatory:** Learned world-model latents have highly anisotropic eigenspectra. Naive isotropic random rank-$k$ nulls (`Rand-Rank`) sit in low-variance noise directions and inflate $z$-scores by $10\times$–$1000\times$ (e.g., $+155.7$ on linearly inert `torso_height`). All primary **Causal Erasure Scores (CES)** in this repository are standardized against **variance-matched `Rand-PCA` nulls** drawn inside the top-$K_{\text{PCA}}$ subspace.

---

## Walkthrough of Key Findings

### 1. The Decodability–Causality Map (22 Concepts, 3 Architectures)

<p align="center">
  <img src="figures/fig1_quadrant_map.png" alt="Figure 1: Decodability vs. Causality Map across 22 concepts" width="90%">
</p>

Crossing Hewitt–Liang linear selectivity $S(v)$ against peak dynamics/planning $\mathrm{CES}(v)$ partitions all 22 physical concepts into four distinct regimes:
- **Q1 (Load-Bearing Linear):** High selectivity and strong causal impact (e.g., `cheetah-run` `forward_vel`, `torso_pitch`; `reacher-easy` `to_target`; LeWM/DINO-WM `block_pos`, `agent_pos`).
- **Q2a (Linearly Inert, Nonlinearly Redundant):** Near-ceiling linear $R^2 > 0.95$, yet strictly null-level causal impact under linear LEACE (`reacher-easy` `joint_vel`, `cheetah-run` `torso_height`, `front_leg_pos`).
- **Q3 (Non-Decodable Causal):** Linearly non-decodable PushT concepts (`agent_vel`, DINO-WM `block_angle`, `agent_to_block`) whose cross-covariance directions intersect high-leverage latent geometry.

---

### 2. Dynamics–Planning Double Dissociation Across Architectures

<p align="center">
  <img src="figures/fig2_dynamics_vs_planning.png" alt="Figure 2: Dynamics vs. Planning Double Dissociation" width="90%">
</p>

Auditing forward dynamics rollouts and downstream planning separately reveals sharp architectural differences:
- **TD-MPC2:** Erasing `reacher-easy` `joint_pos` produces the largest dynamics rollout error in TD-MPC2 ($\mathrm{CES}_{\text{H3}} = +10.58$, $p = 1.00$) with **zero** MPPI planning regret ($+0.01$), whereas `to_target` and `forward_vel` are dual load-bearing.
- **Dense-Latent LeWM vs. Spatial-Patch DINO-WM (PushT):** In dense-latent **LeWM**, block state (`block_pos`, `block_angle`) drives forward dynamics ($\mathrm{CES}_{\text{H3}} = +4.21, +3.63$) without disrupting CEM planning ($+0.48, +0.82$), while agent geometry (`agent_pos`, `agent_to_block`) drives CEM planning ($+3.05, +3.26$) without disrupting dynamics ($-0.64, -0.97$). In spatial-patch **DINO-WM** (Ablation 3 high-resolution CEM, $M=24, K_c=8$, $p=1.00$ across all 5/5 concepts), this double dissociation disappears—both object and agent positions are jointly load-bearing across dynamics and planning.

---

### 3. Autoregressive Latent Self-Repair & Closed-Loop MPPI Collapse

<p align="center">
  <img src="figures/fig3_self_repair_mppi.png" alt="Figure 3: Autoregressive Latent Self-Repair and Closed-Loop MPPI" width="90%">
</p>

After LEACE drives linear decodability to $R^2 \le 0$ at $t_0$, a **single step** of the frozen dynamics model linearly reconstructs erased variables up to $\mathrm{SR}_{H1} = 0.915$ (`pendulum-swingup` `ang_vel`; $0.952$ in `pre_simnorm`), $0.744$ (`cheetah-run` `forward_vel`), and $0.635$ (`torso_pitch`). Full closed-loop receding-horizon MPPI inside MuJoCo (Ablation 1) confirms that **Regime 1** ($t_0$-only erasure) is buffered on high-repair concepts (`torso_pitch`: $906.1 \to 600.2$, $\mathrm{CES}=+0.47$), whereas **Regime 2** (persistent every-step scrubbing) defeats self-repair and collapses control (`torso_pitch`: $158.4$, $\mathrm{CES}=+2.92, p=1.00$; `to_target`: $987.4 \to 18.5$ / $51.3$, $p=1.00$).

---

### 4. Proving Q2a Nonlinear Redundancy (Quadratic/Quantile-Basis LEACE)

<p align="center">
  <img src="figures/fig4_nonlinear_q2a.png" alt="Figure 4: Quadratic/Quantile-Basis LEACE resolves Q2a concepts" width="90%">
</p>

Expanding linear LEACE to a closed-form polynomial + quantile feature basis $\phi(v) = [v, v^2, v^3, \mathbb{I}(v \le q_1), \dots, \mathbb{I}(v \le q_4)]$ (Ablation 2) resolves linearly inert Q2a concepts as **nonlinearly redundant**:
- On **`reacher-easy` `joint_vel`** ($r=13$): nonlinear recoverability drops $0.770 \to 0.455$, H3 rollout MSE spikes **$38\times$** ($0.0002 \to 0.0076$, $5\times$ above rank-13 `Rand-PCA` null $0.0015$), flip rate jumps $0.349 \to 0.906$, and closed-loop policy return collapses $878.7 \to 378.9$ (null $725.5$).
- **Honest negative on Adversarial MLP erasure:** Gradient-based minimax MLP erasure fails linear guardedness ($p_{\text{Lin}} = 0.955$ on Reacher, $0.990$ on Cheetah), whereas closed-form Quad/Quant LEACE guarantees $p_{\text{Lin}} = 0.000$.

---

### 5. Manifold Guardrails & Honest Negative on SPLICE

<p align="center">
  <img src="figures/fig5_guardrails_splice.png" alt="Figure 5: Manifold Guardrails and SPLICE Negative Result" width="90%">
</p>

- **Strictly in-manifold:** Across all **20 main runs**, trace-constrained LEACE keeps held-out median Mahalanobis distance ratio $\le 1.000$ (TD-MPC2: $0.931$–$0.999$; LeWM: $0.996$; DINO-WM: $1.000$), ruling out OOD artifacts.
- **Honest negative on SPLICE:** Under correlated physical kinematics, subspace-preserving SPLICE yields **zero** off-diagonal preservation gain over standard LEACE ($\Delta R^2 = -0.001$ TD-MPC2, $-0.026$ LeWM, $-0.081$ DINO-WM).

---

## Repository Structure

```text
icwm-leace-wm/
├── src/
│   ├── erasure.py                         # Trace-constrained LEACE, SPLICE, Rand-PCA / Rand-Rank nulls, interchange
│   ├── probing.py                         # Hewitt-Liang linear selectivity S(v) & nonlinear recoverability p_NL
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
│   ├── run_ablation_mppi_cl.py            # Ablation 1: Closed-loop receding-horizon MPPI in MuJoCo
│   ├── run_ablation_nonlinear_erasure.py  # Ablation 2: Quad/Quant LEACE vs. Adversarial MLP
│   ├── run_ablation_dinowm_cem_hires.py   # Ablation 3: High-res DINO-WM CEM (M=24, Kc=8, 10 nulls)
│   ├── aggregate_results.py               # Build results/summary_tables.json
│   └── generate_figures.py                # Generate all 5 publication figures (PDF + 300-DPI PNG)
├── results/                               # Committed verified JSON outputs for all 20 main runs + 3 ablations
│   ├── summary_tables.json
│   ├── tdmpc2/                            # 18 per-run JSONs
│   ├── lewm/                              # LeWM PushT JSON
│   ├── dinowm/                            # DINO-WM PushT JSON
│   └── ablations/                         # tdmpc2_mppi_cl.json, nonlinear_erasure.json, dinowm_cem_hires.json
├── figures/                               # All 5 publication figures (.pdf and 300-DPI .png)
├── paper/
│   ├── main_icwm_9p.tex                   # ICWM 2027 9-page-main-text LaTeX source
│   ├── ICWM_2027_Decodable_Neq_Load_Bearing_9p.pdf
│   ├── main.tex                           # Extended 13-page draft (archived)
│   ├── ICWM_2027_Decodable_Neq_Load_Bearing.pdf
│   └── references.bib
├── tests/
│   └── test_erasure.py                    # Unit tests verifying exact guardedness, trace constraint, SPLICE, nulls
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

All verified experimental JSONs are committed under `results/`. You can immediately run the mathematical verification unit tests and regenerate all 5 publication figures from the verified JSONs:

```bash
# Verify LEACE exact guardedness, trace-preserving rescaling, SPLICE, and Rand-PCA nulls
pytest -v

# Regenerate all 5 publication figures (PDF + 300-DPI PNG) from committed results/
python scripts/generate_figures.py
```

### 3. Reproducing All Experiments from Scratch (CPU-Only Laptop)

On macOS (or headless Linux), set headless rendering flags before running MuJoCo / PushT scripts:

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

# Step C: Targeted mechanistic ablations (Ablations 1–3)
python scripts/run_ablation_mppi_cl.py
python scripts/run_ablation_nonlinear_erasure.py
python scripts/run_ablation_dinowm_cem_hires.py

# Step D: Aggregate tables and regenerate figures
python scripts/aggregate_results.py
python scripts/generate_figures.py
```

---

## Compute Budget & Reproducibility

Every experiment in this repository—all **20 main runs** and all **3 targeted ablations** (Ablation 2: `1102.2 s`; Ablation 3 high-res DINO-WM CEM: `3666.0 s` using exact PyTorch `scaled_dot_product_attention`, $1.54\times$ CPU speedup with $\max|\Delta| = 6.09 \times 10^{-5}$)—was executed locally on a single fanless **24 GB Apple Silicon M5 MacBook Air (CPU only)** with **zero GPU usage** and **zero model pretraining**. All random seeds and null draws are fixed and deterministic.

---

## Citation

If you find this framework or benchmark useful, please cite:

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
