"""Frozen TD-MPC2 (5M single-task DMControl) loader, rollout engine, and MPPI planner.

Matches nicklashansen/tdmpc2 official checkpoints (SimNorm V=8, LayerNorm+Mish,
101-bin symlog two-hot reward/Q heads) with clean hooks for Pre-SimNorm and
Post-SimNorm concept erasure under Regime 1 (t0-only) and Regime 2 (every-step).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


def simnorm(x: torch.Tensor, v: int = 8) -> torch.Tensor:
    shape = x.shape
    x = x.view(*shape[:-1], -1, v)
    x = F.softmax(x, dim=-1)
    return x.view(*shape)


def two_hot_inv(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    val = torch.sum(probs * bins, dim=-1)
    return symexp(val)


@dataclass
class TDMPCEraserHook:
    """Applies a linear concept eraser (proj, mean) in either pre- or post-SimNorm space."""

    proj: torch.Tensor  # (d, d) float32
    mean: torch.Tensor  # (d,) float32
    space: str = "post_simnorm"  # "pre_simnorm" or "post_simnorm"
    resimnorm_post: bool = False  # optionally re-normalize if space == "post_simnorm"

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) @ self.proj.T + self.mean


class FrozenTDMPC2(nn.Module):
    """Exact inference wrapper for official nicklashansen/tdmpc2 5M DMControl checkpoints."""

    def __init__(self, ckpt_path: str, device: str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.metadata = ckpt.get("metadata", {})
        sd = ckpt["model"]

        is_normed = "_encoder.state.0.weight" in sd
        if is_normed:
            enc_k = (
                "_encoder.state.0.weight", "_encoder.state.0.bias",
                "_encoder.state.0.ln.weight", "_encoder.state.0.ln.bias",
                "_encoder.state.1.weight", "_encoder.state.1.bias",
                "_encoder.state.1.ln.weight", "_encoder.state.1.ln.bias",
            )
            dyn_k = (
                "_dynamics.0.weight", "_dynamics.0.bias", "_dynamics.0.ln.weight", "_dynamics.0.ln.bias",
                "_dynamics.1.weight", "_dynamics.1.bias", "_dynamics.1.ln.weight", "_dynamics.1.ln.bias",
                "_dynamics.2.weight", "_dynamics.2.bias", "_dynamics.2.ln.weight", "_dynamics.2.ln.bias",
            )
            rew_k = (
                "_reward.0.weight", "_reward.0.bias", "_reward.0.ln.weight", "_reward.0.ln.bias",
                "_reward.1.weight", "_reward.1.bias", "_reward.1.ln.weight", "_reward.1.ln.bias",
                "_reward.2.weight", "_reward.2.bias",
            )
            pi_k = (
                "_pi.0.weight", "_pi.0.bias", "_pi.0.ln.weight", "_pi.0.ln.bias",
                "_pi.1.weight", "_pi.1.bias", "_pi.1.ln.weight", "_pi.1.ln.bias",
                "_pi.2.weight", "_pi.2.bias",
            )
        else:
            enc_k = (
                "_encoder.state.1.weight", "_encoder.state.1.bias",
                "_encoder.state.2.weight", "_encoder.state.2.bias",
                "_encoder.state.4.weight", "_encoder.state.4.bias",
                "_encoder.state.5.weight", "_encoder.state.5.bias",
            )
            dyn_k = (
                "_dynamics.0.0.weight", "_dynamics.0.0.bias", "_dynamics.0.1.weight", "_dynamics.0.1.bias",
                "_dynamics.0.3.weight", "_dynamics.0.3.bias", "_dynamics.0.4.weight", "_dynamics.0.4.bias",
                "_dynamics.0.6.weight", "_dynamics.0.6.bias", "_dynamics.1.weight", "_dynamics.1.bias",
            )
            rew_k = (
                "_reward.0.weight", "_reward.0.bias", "_reward.1.weight", "_reward.1.bias",
                "_reward.3.weight", "_reward.3.bias", "_reward.4.weight", "_reward.4.bias",
                "_reward.6.weight", "_reward.6.bias",
            )
            pi_k = (
                "_pi.0.weight", "_pi.0.bias", "_pi.1.weight", "_pi.1.bias",
                "_pi.3.weight", "_pi.3.bias", "_pi.4.weight", "_pi.4.bias",
                "_pi.6.weight", "_pi.6.bias",
            )

        self.obs_dim = int(sd[enc_k[0]].shape[1])
        self.enc_dim = int(sd[enc_k[0]].shape[0])
        self.latent_dim = int(sd[enc_k[4]].shape[0])
        self.action_dim = int(sd[dyn_k[0]].shape[1] - self.latent_dim)
        self.simnorm_dim = int(self.metadata.get("simnorm_dim", 8))
        self.num_bins = int(self.metadata.get("num_bins", 101))
        self.vmin = float(self.metadata.get("vmin", -10.0))
        self.vmax = float(self.metadata.get("vmax", 10.0))
        self.num_q = int(sd["_Qs.params.0"].shape[0])

        self.register_buffer("bins", torch.linspace(self.vmin, self.vmax, self.num_bins))

        # Encoder: Linear -> LN -> Mish -> Linear -> LN -> SimNorm
        self.enc_fc1 = nn.Linear(self.obs_dim, self.enc_dim)
        self.enc_ln1 = nn.LayerNorm(self.enc_dim)
        self.enc_fc2 = nn.Linear(self.enc_dim, self.latent_dim)
        self.enc_ln2 = nn.LayerNorm(self.latent_dim)

        self.enc_fc1.weight.data.copy_(sd[enc_k[0]])
        self.enc_fc1.bias.data.copy_(sd[enc_k[1]])
        self.enc_ln1.weight.data.copy_(sd[enc_k[2]])
        self.enc_ln1.bias.data.copy_(sd[enc_k[3]])
        self.enc_fc2.weight.data.copy_(sd[enc_k[4]])
        self.enc_fc2.bias.data.copy_(sd[enc_k[5]])
        self.enc_ln2.weight.data.copy_(sd[enc_k[6]])
        self.enc_ln2.bias.data.copy_(sd[enc_k[7]])

        # Dynamics: 3-layer MLP with LN+Mish -> LN -> SimNorm
        self.dyn_fc1 = nn.Linear(self.latent_dim + self.action_dim, self.latent_dim)
        self.dyn_ln1 = nn.LayerNorm(self.latent_dim)
        self.dyn_fc2 = nn.Linear(self.latent_dim, self.latent_dim)
        self.dyn_ln2 = nn.LayerNorm(self.latent_dim)
        self.dyn_fc3 = nn.Linear(self.latent_dim, self.latent_dim)
        self.dyn_ln3 = nn.LayerNorm(self.latent_dim)

        self.dyn_fc1.weight.data.copy_(sd[dyn_k[0]])
        self.dyn_fc1.bias.data.copy_(sd[dyn_k[1]])
        self.dyn_ln1.weight.data.copy_(sd[dyn_k[2]])
        self.dyn_ln1.bias.data.copy_(sd[dyn_k[3]])
        self.dyn_fc2.weight.data.copy_(sd[dyn_k[4]])
        self.dyn_fc2.bias.data.copy_(sd[dyn_k[5]])
        self.dyn_ln2.weight.data.copy_(sd[dyn_k[6]])
        self.dyn_ln2.bias.data.copy_(sd[dyn_k[7]])
        self.dyn_fc3.weight.data.copy_(sd[dyn_k[8]])
        self.dyn_fc3.bias.data.copy_(sd[dyn_k[9]])
        self.dyn_ln3.weight.data.copy_(sd[dyn_k[10]])
        self.dyn_ln3.bias.data.copy_(sd[dyn_k[11]])

        # Reward head
        self.rew_fc1 = nn.Linear(self.latent_dim + self.action_dim, self.latent_dim)
        self.rew_ln1 = nn.LayerNorm(self.latent_dim)
        self.rew_fc2 = nn.Linear(self.latent_dim, self.latent_dim)
        self.rew_ln2 = nn.LayerNorm(self.latent_dim)
        self.rew_fc3 = nn.Linear(self.latent_dim, self.num_bins)

        self.rew_fc1.weight.data.copy_(sd[rew_k[0]])
        self.rew_fc1.bias.data.copy_(sd[rew_k[1]])
        self.rew_ln1.weight.data.copy_(sd[rew_k[2]])
        self.rew_ln1.bias.data.copy_(sd[rew_k[3]])
        self.rew_fc2.weight.data.copy_(sd[rew_k[4]])
        self.rew_fc2.bias.data.copy_(sd[rew_k[5]])
        self.rew_ln2.weight.data.copy_(sd[rew_k[6]])
        self.rew_ln2.bias.data.copy_(sd[rew_k[7]])
        self.rew_fc3.weight.data.copy_(sd[rew_k[8]])
        self.rew_fc3.bias.data.copy_(sd[rew_k[9]])

        # Policy prior _pi
        self.pi_fc1 = nn.Linear(self.latent_dim, self.latent_dim)
        self.pi_ln1 = nn.LayerNorm(self.latent_dim)
        self.pi_fc2 = nn.Linear(self.latent_dim, self.latent_dim)
        self.pi_ln2 = nn.LayerNorm(self.latent_dim)
        self.pi_fc3 = nn.Linear(self.latent_dim, 2 * self.action_dim)

        self.pi_fc1.weight.data.copy_(sd[pi_k[0]])
        self.pi_fc1.bias.data.copy_(sd[pi_k[1]])
        self.pi_ln1.weight.data.copy_(sd[pi_k[2]])
        self.pi_ln1.bias.data.copy_(sd[pi_k[3]])
        self.pi_fc2.weight.data.copy_(sd[pi_k[4]])
        self.pi_fc2.bias.data.copy_(sd[pi_k[5]])
        self.pi_ln2.weight.data.copy_(sd[pi_k[6]])
        self.pi_ln2.bias.data.copy_(sd[pi_k[7]])
        self.pi_fc3.weight.data.copy_(sd[pi_k[8]])
        self.pi_fc3.bias.data.copy_(sd[pi_k[9]])

        # Q-ensemble parameters (vectorized across num_q=5)
        for i in range(10):
            self.register_buffer(f"q_p{i}", sd[f"_Qs.params.{i}"].clone())

        self.to(self.device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(
        self,
        obs: torch.Tensor,
        hook: Optional[TDMPCEraserHook] = None,
        return_pre: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        h = F.mish(self.enc_ln1(self.enc_fc1(obs)))
        h_pre = self.enc_ln2(self.enc_fc2(h))
        if hook is not None and hook.space == "pre_simnorm":
            h_pre = hook.apply(h_pre)
        z = simnorm(h_pre, self.simnorm_dim)
        if hook is not None and hook.space == "post_simnorm":
            z = hook.apply(z)
        if return_pre:
            return z, h_pre
        return z

    @torch.no_grad()
    def step_dynamics(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        hook: Optional[TDMPCEraserHook] = None,
        return_pre: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([z, action], dim=-1)
        h = F.mish(self.dyn_ln1(self.dyn_fc1(za)))
        h = F.mish(self.dyn_ln2(self.dyn_fc2(h)))
        h_pre = self.dyn_ln3(self.dyn_fc3(h))
        if hook is not None and hook.space == "pre_simnorm":
            h_pre = hook.apply(h_pre)
        z_next = simnorm(h_pre, self.simnorm_dim)
        if hook is not None and hook.space == "post_simnorm":
            z_next = hook.apply(z_next)
        if return_pre:
            return z_next, h_pre
        return z_next

    @torch.no_grad()
    def predict_reward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        za = torch.cat([z, action], dim=-1)
        h = F.mish(self.rew_ln1(self.rew_fc1(za)))
        h = F.mish(self.rew_ln2(self.rew_fc2(h)))
        logits = self.rew_fc3(h)
        return two_hot_inv(logits, self.bins)

    @torch.no_grad()
    def act_pi(
        self,
        z: torch.Tensor,
        deterministic: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        h = F.mish(self.pi_ln1(self.pi_fc1(z)))
        h = F.mish(self.pi_ln2(self.pi_fc2(h)))
        mean, log_std = self.pi_fc3(h).chunk(2, dim=-1)
        if deterministic:
            return torch.tanh(mean)
        log_std = -10.0 + 0.5 * (2.0 - (-10.0)) * (torch.tanh(log_std) + 1.0)
        eps = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        return torch.tanh(mean + eps * torch.exp(log_std))

    @torch.no_grad()
    def predict_q(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return mean ensemble Q-value across all 5 Q-networks (fast bmm path)."""
        za = torch.cat([z, action], dim=-1)
        orig_shape = za.shape[:-1]
        za_flat = za.reshape(-1, za.shape[-1])
        B = za_flat.shape[0]
        x = za_flat.unsqueeze(0).expand(self.num_q, B, -1)
        h = torch.bmm(x, self.q_p0.transpose(1, 2)) + self.q_p1.unsqueeze(1)
        h = F.layer_norm(h, (h.shape[-1],)) * self.q_p2.unsqueeze(1) + self.q_p3.unsqueeze(1)
        h = F.mish(h)
        h = torch.bmm(h, self.q_p4.transpose(1, 2)) + self.q_p5.unsqueeze(1)
        h = F.layer_norm(h, (h.shape[-1],)) * self.q_p6.unsqueeze(1) + self.q_p7.unsqueeze(1)
        h = F.mish(h)
        logits = torch.bmm(h, self.q_p8.transpose(1, 2)) + self.q_p9.unsqueeze(1)
        q_vals = two_hot_inv(logits, self.bins).mean(dim=0)
        return q_vals.view(*orig_shape)

    @torch.no_grad()
    def score_action_sequences(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        step_hook: Optional[TDMPCEraserHook] = None,
        gamma: float = 0.99,
    ) -> torch.Tensor:
        """Evaluate discounted H-step return + terminal Q for candidate action sequences.

        Args:
            z0: (N, D) or (D,) initial latent state (already erased if Regime 1 or 2).
            actions: (H, N, A) candidate action sequences.
            step_hook: eraser hook applied at every dynamics step (Regime 2) or None (Regime 1 / clean).
        Returns:
            returns: (N,) predicted discounted value for each candidate sequence.
        """
        H, N, _ = actions.shape
        z = z0.unsqueeze(0).expand(N, -1) if z0.ndim == 1 else z0
        total = torch.zeros(N, device=z.device, dtype=z.dtype)
        discount = 1.0
        for t in range(H):
            a_t = actions[t]
            total = total + discount * self.predict_reward(z, a_t)
            z = self.step_dynamics(z, a_t, hook=step_hook)
            discount *= gamma
        a_term = self.act_pi(z, deterministic=True)
        total = total + discount * self.predict_q(z, a_term)
        return total

    @torch.no_grad()
    def plan_mppi(
        self,
        obs: torch.Tensor,
        hook: Optional[TDMPCEraserHook] = None,
        regime: str = "none",  # "none", "t0", "every_step"
        horizon: int = 3,
        num_samples: int = 256,
        num_pi_trajs: int = 24,
        iterations: int = 6,
        num_elites: int = 32,
        temperature: float = 0.5,
        gamma: float = 0.99,
        prev_mean: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run TD-MPC2 MPPI planning from raw observation `obs` (obs_dim,)."""
        init_hook = hook if regime in ("t0", "every_step") else None
        step_hook = hook if regime == "every_step" else None

        z0 = self.encode(obs.unsqueeze(0), hook=init_hook).squeeze(0)  # (D,)

        # 1. Policy prior trajectories
        pi_actions = torch.empty((horizon, num_pi_trajs, self.action_dim), device=self.device)
        z_pi = z0.unsqueeze(0).expand(num_pi_trajs, -1)
        for t in range(horizon):
            a_t = self.act_pi(z_pi, deterministic=(t == 0 and num_pi_trajs == 1), generator=generator)
            pi_actions[t] = a_t
            if t < horizon - 1:
                z_pi = self.step_dynamics(z_pi, a_t, hook=step_hook)

        # 2. Initialize MPPI distribution
        mean = torch.zeros((horizon, self.action_dim), device=self.device)
        if prev_mean is not None:
            mean[:-1] = prev_mean[1:]
        std = torch.full((horizon, self.action_dim), 2.0, device=self.device)

        n_gauss = num_samples - num_pi_trajs
        for _ in range(iterations):
            noise = torch.randn((horizon, n_gauss, self.action_dim), device=self.device, generator=generator)
            gauss_actions = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1.0, 1.0)
            actions = torch.cat([pi_actions, gauss_actions], dim=1)  # (H, N, A)

            vals = self.score_action_sequences(z0, actions, step_hook=step_hook, gamma=gamma)
            elite_vals, elite_idx = torch.topk(vals, num_elites, dim=0)
            elite_actions = actions[:, elite_idx, :]  # (H, E, A)

            max_v = elite_vals.max()
            weights = torch.exp(temperature * (elite_vals - max_v))
            weights = weights / (weights.sum() + 1e-9)

            w = weights.view(1, num_elites, 1)
            mean = (w * elite_actions).sum(dim=1)
            std = torch.sqrt(((w * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1)).clamp(min=0.05**2)).clamp(0.05, 2.0)

        # Pick top-weighted elite action for deterministic eval
        best_action = mean[0].clamp(-1.0, 1.0)
        return best_action, mean
