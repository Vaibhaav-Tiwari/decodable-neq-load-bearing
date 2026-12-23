"""Step 6 Ablation 2: Nonlinear / Quadratic Concept Erasure on Flagship Q2a vs Q1 Concepts.

Directly tests whether TD-MPC2 Q2a concepts (cheetah-run torso_height, reacher-easy joint_vel),
which are linearly inert under LEACE yet retain post-LEACE nonlinear R^2 = 0.78-0.96, are:
  (a) nonlinearly redundant load-bearing (causal damage emerges once nonlinear info is erased), OR
  (b) genuinely epiphenomenal (remain causally inert even after nonlinear erasure).

Compares 3 matched-distortion interventions against Q1 positive controls (forward_vel, to_target):
  1. Linear LEACE (rank k)
  2. Quadratic + Quantile-Basis LEACE (Quirke & Belrose 2025 style: erases [Z, Z^2, cross, quantiles])
  3. Adversarial MLP Nonlinear Eraser (residual MLP scrubber trained against an alternating MLP probe
     adversary, compared directly against a norm-matched random nonlinear MLP perturbation).
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from scripts.run_tdmpc2_experiments import (
    collect_trajectories,
    eval_closed_loop_pi,
    evaluate_causal_metrics,
    make_hook,
)
from src.erasure import fit_leace, sample_null_erasers
from src.models.tdmpc2 import FrozenTDMPC2, TDMPCEraserHook
from src.probing import fit_nonlinear_probes, fit_ridge_probe, split_by_episode_id


class ResidualNonlinearEraser(nn.Module):
    """Lightweight residual nonlinear scrubber z' = z + f_theta(z)."""

    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


class NonlinearEraserHook:
    """Drop-in hook compatible with FrozenTDMPC2.encode / step_dynamics."""

    def __init__(self, fn, space: str = "post_simnorm") -> None:
        self.fn = fn
        self.space = space

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


def build_quadratic_quantile_basis(Y_tr: np.ndarray) -> np.ndarray:
    """Build [Z, Z^2, cross-terms, 5-quantile indicators] nonlinear target basis."""
    scaler = StandardScaler().fit(Y_tr)
    Ys = scaler.transform(Y_tr)
    poly = PolynomialFeatures(degree=2, include_bias=False).fit_transform(Ys)
    quant_cols = []
    for j in range(Ys.shape[1]):
        qs = np.quantile(Ys[:, j], [0.2, 0.4, 0.6, 0.8])
        bins = np.digitize(Ys[:, j], qs)
        onehot = np.eye(5, dtype=np.float64)[bins][:, :-1]  # 4 indicators
        quant_cols.append(onehot)
    return np.concatenate([poly] + quant_cols, axis=1)


def fit_adversarial_mlp_eraser(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    seed: int = 42,
    steps: int = 300,
    lambda_dist: float = 0.35,
) -> Tuple[ResidualNonlinearEraser, float]:
    """Train residual nonlinear eraser against an alternating 2-layer MLP adversary."""
    torch.manual_seed(seed)
    d_x, d_y = X_tr.shape[1], Y_tr.shape[1]
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    y_std = Y_tr.std(axis=0, keepdims=True) + 1e-6
    Yn = (Y_tr - y_mean) / y_std

    xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(Yn.astype(np.float32))

    eraser = ResidualNonlinearEraser(d_x, hidden=128)
    adv = nn.Sequential(
        nn.Linear(d_x, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, d_y),
    )
    opt_e = torch.optim.Adam(eraser.parameters(), lr=3e-3, weight_decay=1e-4)
    opt_a = torch.optim.Adam(adv.parameters(), lr=5e-3, weight_decay=1e-4)

    n = len(xt)
    bs = min(256, n)
    # Warm-start adversary on clean features
    for _ in range(80):
        idx = torch.randint(0, n, (bs,))
        opt_a.zero_grad()
        loss_a = F.mse_loss(adv(xt[idx]), yt[idx])
        loss_a.backward()
        opt_a.step()

    # Alternating adversarial scrubbing
    for _ in range(steps):
        # 2 adversary steps
        for _ in range(2):
            idx = torch.randint(0, n, (bs,))
            opt_a.zero_grad()
            with torch.no_grad():
                x_er = eraser(xt[idx])
            loss_a = F.mse_loss(adv(x_er), yt[idx])
            loss_a.backward()
            opt_a.step()

        # 1 eraser step: drive adversary predictions toward 0 (mean) with minimal latent distortion
        idx = torch.randint(0, n, (bs,))
        opt_e.zero_grad()
        x_er = eraser(xt[idx])
        pred = adv(x_er)
        # Push pred toward zero-mean constant (minimizing variance explained without exploding pred)
        loss_erase = torch.mean(pred ** 2)
        loss_dist = torch.mean(torch.sum((x_er - xt[idx]) ** 2, dim=-1))
        loss_e = loss_erase + lambda_dist * loss_dist
        loss_e.backward()
        opt_e.step()

    eraser.eval()
    for p in eraser.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        dist = float(torch.mean(torch.sum((eraser(xt) - xt) ** 2, dim=-1)).item())
    return eraser, dist


def make_matched_random_mlp(dim: int, X_ref: np.ndarray, target_mse: float, seed: int) -> ResidualNonlinearEraser:
    """Create a random nonlinear residual perturbation matched to exact target_mse."""
    torch.manual_seed(seed)
    rand_m = ResidualNonlinearEraser(dim, hidden=128)
    nn.init.normal_(rand_m.net[-1].weight, std=0.05)
    nn.init.zeros_(rand_m.net[-1].bias)
    rand_m.eval()
    xt = torch.from_numpy(X_ref.astype(np.float32))
    with torch.no_grad():
        delta = rand_m.net(xt)
        cur_mse = float(torch.mean(torch.sum(delta ** 2, dim=-1)).item())
        scale = float(np.sqrt(target_mse / max(cur_mse, 1e-12)))
        rand_m.net[-1].weight.mul_(scale)
        rand_m.net[-1].bias.mul_(scale)
    for p in rand_m.parameters():
        p.requires_grad_(False)
    return rand_m


TARGETS = [
    ("cheetah", "run", "post_simnorm", ["torso_height", "forward_vel"]),
    ("reacher", "easy", "post_simnorm", ["joint_vel", "to_target"]),
]


def main() -> None:
    os.makedirs("results/ablations", exist_ok=True)
    t0 = time.time()
    results: Dict[str, object] = {"targets": {}}

    for dom, task, space, concepts in TARGETS:
        tkey = f"{dom}-{task}|{space}"
        results["targets"][tkey] = {}
        print(f"\n=== Nonlinear / Quadratic Erasure Ablation: {tkey} ===")

        for seed_id in (1, 2, 3):
            ckpt = f"data/checkpoints/tdmpc2/dmcontrol/{dom}-{task}-{seed_id}.pt"
            model = FrozenTDMPC2(ckpt)
            data = collect_trajectories(dom, task, model, n_episodes=60, horizon_collect=5, stride=5, seed=seed_id)
            ep_ids = data["ep_ids"]
            tr_mask, te_mask = split_by_episode_id(ep_ids, train_frac=0.5, seed=42)

            X_tr = data["z_post"][tr_mask]
            X_te = data["z_post"][te_mask]
            obs_te = data["obs"][te_mask]
            act_seq_te = data["act_seq"][te_mask]
            z_fut_te = data["z_fut"][te_mask]

            rng = np.random.default_rng(100 + seed_id)
            eval_idx = np.sort(rng.choice(len(obs_te), size=min(400, len(obs_te)), replace=False))
            obs_ev, act_ev, z_fut_ev = obs_te[eval_idx], act_seq_te[eval_idx], z_fut_te[eval_idx]
            mppi_idx = rng.choice(len(obs_ev), size=min(64, len(obs_ev)), replace=False)

            gen = torch.Generator().manual_seed(200 + seed_id)
            with torch.no_grad():
                z0_c = model.encode(torch.from_numpy(obs_ev))
                a0_t = torch.from_numpy(act_ev[:, 0, :])
                clean_rew = model.predict_reward(z0_c, a0_t)
                clean_q = model.predict_q(z0_c, a0_t)
                clean_pi = model.act_pi(z0_c, deterministic=True)
                z_m = z0_c[mppi_idx]
                pi_m = model.act_pi(z_m, deterministic=True)
                cand_acts = (pi_m[:, None, None, :] + torch.randn((len(mppi_idx), 3, 32, model.action_dim), generator=gen) * 0.6).clamp(-1.0, 1.0)
                cand_acts[:, 0, 0, :] = pi_m
                clean_vals = model.score_action_sequences(
                    z_m.unsqueeze(1).expand(len(mppi_idx), 32, -1).reshape(-1, model.latent_dim),
                    cand_acts.permute(1, 0, 2, 3).reshape(3, -1, model.action_dim),
                ).reshape(len(mppi_idx), 32)

            clean_pi_ret = float(np.mean(eval_closed_loop_pi(dom, task, model, None, n_episodes=15, seed_offset=5000 + 100 * seed_id)))
            seed_out: Dict[str, object] = {"clean_pi_ret": clean_pi_ret, "concepts": {}}

            for cname in concepts:
                Y_tr = data["concepts"][cname][tr_mask]
                Y_te = data["concepts"][cname][te_mask]

                # 1. Linear LEACE
                er_lin = fit_leace(X_tr, Y_tr, constrain_cov_trace=True)
                hook_lin = make_hook(er_lin, space)

                # 2. Quadratic + Quantile-Basis LEACE
                Phi_tr = build_quadratic_quantile_basis(Y_tr)
                er_quad = fit_leace(X_tr, Phi_tr, constrain_cov_trace=True)
                hook_quad = make_hook(er_quad, space)
                null_quad = sample_null_erasers(X_tr, er_quad, n_draws=10, seed=300 + seed_id)["Rand-PCA"]

                # 3. Adversarial MLP Nonlinear Eraser + Norm-Matched Random MLP Nulls (5 draws)
                adv_mlp, _ = fit_adversarial_mlp_eraser(X_tr, Y_tr, seed=42 + seed_id, steps=300, lambda_dist=0.35)
                with torch.no_grad():
                    X_tr_adv = adv_mlp(torch.from_numpy(X_tr.astype(np.float32))).numpy().astype(np.float64)
                    X_te_adv = adv_mlp(torch.from_numpy(X_te.astype(np.float32))).numpy().astype(np.float64)
                adv_mse_te = float(np.mean(np.sum((X_te_adv - X_te) ** 2, axis=-1)))
                hook_adv = NonlinearEraserHook(adv_mlp, space=space)

                rand_mlps = [make_matched_random_mlp(X_tr.shape[1], X_te, adv_mse_te, seed=900 + 10 * seed_id + j) for j in range(5)]

                def _audit(name: str, hook, X_tr_m: np.ndarray, X_te_m: np.ndarray, run_probes: bool = True) -> Dict[str, object]:
                    m = evaluate_causal_metrics(
                        model, obs_ev, act_ev, z_fut_ev, hook, "t0",
                        mppi_idx, cand_acts, clean_vals, clean_rew, clean_q, clean_pi,
                    )
                    pi_r = float(np.mean(eval_closed_loop_pi(dom, task, model, hook, n_episodes=15, seed_offset=5000 + 100 * seed_id)))
                    rec = {
                        "distortion_mse": float(np.mean(np.sum((X_te_m - X_te) ** 2, axis=-1))),
                        "H3": m["rollout_mse"]["H3"],
                        "flip": m["mppi_flip_rate"],
                        "regret": m["mppi_plan_regret"],
                        "q_mse": m["q_shift_mse"],
                        "pi_ret": pi_r,
                    }
                    if run_probes:
                        plin = fit_ridge_probe(X_tr_m, Y_tr, X_te_m, Y_te).r2
                        pnl = fit_nonlinear_probes(X_tr_m, Y_tr, X_te_m, Y_te, seed=42, max_kernel_samples=1000)
                        rec["post_lin_r2"] = plin
                        rec["post_mlp_r2"] = pnl.r2_mlp
                        rec["post_rbf_r2"] = pnl.r2_rbf
                        rec["post_quad_r2"] = pnl.r2_quad
                        rec["post_nl_max"] = pnl.r2_max
                    return rec

                res_lin = _audit("linear_leace", hook_lin, er_lin(X_tr), er_lin(X_te))
                res_quad = _audit("quad_leace", hook_quad, er_quad(X_tr), er_quad(X_te))
                res_adv = _audit("adv_mlp", hook_adv, X_tr_adv, X_te_adv)

                # Matched null averages for quad_leace and adv_mlp
                nq_metrics = [
                    evaluate_causal_metrics(
                        model, obs_ev, act_ev, z_fut_ev, make_hook(en, space), "t0",
                        mppi_idx, cand_acts, clean_vals, clean_rew, clean_q, clean_pi,
                    )
                    for en in null_quad
                ]
                nq_pi = [float(np.mean(eval_closed_loop_pi(dom, task, model, make_hook(en, space), n_episodes=10, seed_offset=5000 + 100 * seed_id))) for en in null_quad[:5]]

                nm_metrics, nm_pi = [], []
                for rm in rand_mlps:
                    h_rm = NonlinearEraserHook(rm, space=space)
                    nm_metrics.append(evaluate_causal_metrics(
                        model, obs_ev, act_ev, z_fut_ev, h_rm, "t0",
                        mppi_idx, cand_acts, clean_vals, clean_rew, clean_q, clean_pi,
                    ))
                    nm_pi.append(float(np.mean(eval_closed_loop_pi(dom, task, model, h_rm, n_episodes=10, seed_offset=5000 + 100 * seed_id))))

                seed_out["concepts"][cname] = {
                    "linear_leace": res_lin,
                    "quad_leace": res_quad,
                    "quad_leace_rank": er_quad.rank,
                    "quad_null_pca": {
                        "H3": float(np.mean([m["rollout_mse"]["H3"] for m in nq_metrics])),
                        "flip": float(np.mean([m["mppi_flip_rate"] for m in nq_metrics])),
                        "regret": float(np.mean([m["mppi_plan_regret"] for m in nq_metrics])),
                        "q_mse": float(np.mean([m["q_shift_mse"] for m in nq_metrics])),
                        "pi_ret": float(np.mean(nq_pi)),
                    },
                    "adv_mlp": res_adv,
                    "adv_null_rand_mlp": {
                        "distortion_mse": adv_mse_te,
                        "H3": float(np.mean([m["rollout_mse"]["H3"] for m in nm_metrics])),
                        "flip": float(np.mean([m["mppi_flip_rate"] for m in nm_metrics])),
                        "regret": float(np.mean([m["mppi_plan_regret"] for m in nm_metrics])),
                        "q_mse": float(np.mean([m["q_shift_mse"] for m in nm_metrics])),
                        "pi_ret": float(np.mean(nm_pi)),
                    },
                }
                print(
                    f"  [{tkey} s{seed_id}] {cname:12s} | "
                    f"Lin: pNL={res_lin['post_nl_max']:.2f} H3={res_lin['H3']:.4f} Pi={res_lin['pi_ret']:.0f} | "
                    f"Quad(r={er_quad.rank}): pNL={res_quad['post_nl_max']:.2f} H3={res_quad['H3']:.4f}(null={np.mean([m['rollout_mse']['H3'] for m in nq_metrics]):.4f}) Pi={res_quad['pi_ret']:.0f}(null={np.mean(nq_pi):.0f}) | "
                    f"AdvMLP: pNL={res_adv['post_nl_max']:.2f} H3={res_adv['H3']:.4f}(null={np.mean([m['rollout_mse']['H3'] for m in nm_metrics]):.4f}) Pi={res_adv['pi_ret']:.0f}(null={np.mean(nm_pi):.0f})"
                )

            results["targets"][tkey][f"s{seed_id}"] = seed_out

    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    out_path = "results/ablations/nonlinear_erasure.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path} ({results['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
