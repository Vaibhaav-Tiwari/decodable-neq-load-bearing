"""Exact inference wrapper for frozen LeWM checkpoints (quentinll/lewm-*).

Loads weights.pt with strict=True (zero external dependencies beyond PyTorch),
exposing both raw ViT [CLS] embeddings and SIGReg-projected latents z_t in R^192,
plus Regime 1 (t0-only) and Regime 2 (every-step) causal erasure hooks for the
6-layer AdaLN-Zero causal Transformer predictor and CEM goal-reaching planner.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LeWMEraserHook:
    proj: torch.Tensor  # (192, 192) float32
    mean: torch.Tensor  # (192,) float32

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) @ self.proj.T + self.mean


class _ViTPatchEmbeddings(nn.Module):
    def __init__(self, hidden_size: int = 192, patch_size: int = 14) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)


class _ViTEmbeddings(nn.Module):
    def __init__(self, hidden_size: int = 192, patch_size: int = 14, image_size: int = 224) -> None:
        super().__init__()
        n_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches + 1, hidden_size))
        self.patch_embeddings = _ViTPatchEmbeddings(hidden_size, patch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B = pixel_values.shape[0]
        x = self.patch_embeddings.projection(pixel_values).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1)
        return torch.cat([cls, x], dim=1) + self.position_embeddings


class _ViTSelfAttention(nn.Module):
    def __init__(self, hidden_size: int = 192, num_heads: int = 3) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q = self.query(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(B, N, C)


class _ViTAttentionOutput(nn.Module):
    def __init__(self, hidden_size: int = 192) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)


class _ViTAttention(nn.Module):
    def __init__(self, hidden_size: int = 192, num_heads: int = 3) -> None:
        super().__init__()
        self.attention = _ViTSelfAttention(hidden_size, num_heads)
        self.output = _ViTAttentionOutput(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.dense(self.attention(x))


class _ViTIntermediate(nn.Module):
    def __init__(self, hidden_size: int = 192, mlp_dim: int = 768) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, mlp_dim)


class _ViTOutput(nn.Module):
    def __init__(self, hidden_size: int = 192, mlp_dim: int = 768) -> None:
        super().__init__()
        self.dense = nn.Linear(mlp_dim, hidden_size)


class _ViTLayer(nn.Module):
    def __init__(self, hidden_size: int = 192, num_heads: int = 3, mlp_dim: int = 768) -> None:
        super().__init__()
        self.attention = _ViTAttention(hidden_size, num_heads)
        self.intermediate = _ViTIntermediate(hidden_size, mlp_dim)
        self.output = _ViTOutput(hidden_size, mlp_dim)
        self.layernorm_before = nn.LayerNorm(hidden_size, eps=1e-12)
        self.layernorm_after = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.layernorm_before(x))
        h = F.gelu(self.intermediate.dense(self.layernorm_after(x)))
        x = x + self.output.dense(h)
        return x


class _ViTEncoderStack(nn.Module):
    def __init__(self, depth: int = 12, hidden_size: int = 192, num_heads: int = 3, mlp_dim: int = 768) -> None:
        super().__init__()
        self.layer = nn.ModuleList([_ViTLayer(hidden_size, num_heads, mlp_dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.layer:
            x = blk(x)
        return x


class ViTTinyEncoder(nn.Module):
    def __init__(self, hidden_size: int = 192, depth: int = 12, num_heads: int = 3, patch_size: int = 14, image_size: int = 224) -> None:
        super().__init__()
        self.embeddings = _ViTEmbeddings(hidden_size, patch_size, image_size)
        self.encoder = _ViTEncoderStack(depth, hidden_size, num_heads, hidden_size * 4)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(pixel_values)
        x = self.encoder(x)
        x = self.layernorm(x)
        return x[:, 0, :]  # [CLS] token


class _LeWMMLP(nn.Module):
    def __init__(self, input_dim: int = 192, hidden_dim: int = 2048, output_dim: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        out = self.net(x.reshape(-1, x.shape[-1]))
        return out.view(*orig_shape, -1)


class _ActionEmbedder(nn.Module):
    def __init__(self, input_dim: int = 10, emb_dim: int = 192) -> None:
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, input_dim, kernel_size=1)
        self.embed = nn.Sequential(
            nn.Linear(input_dim, 768),
            nn.SiLU(),
            nn.Linear(768, emb_dim),
        )

    def forward(self, act: torch.Tensor) -> torch.Tensor:
        # act: (B, T, input_dim)
        x = self.patch_embed(act.transpose(1, 2)).transpose(1, 2)
        return self.embed(x)


class _PredAttn(nn.Module):
    def __init__(self, dim: int = 192, heads: int = 16, dim_head: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.norm(x) * (1.0 + scale) + shift
        qkv = self.to_qkv(h).chunk(3, dim=-1)
        q, k, v = [t.view(B, T, self.heads, self.dim_head).transpose(1, 2) for t in qkv]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, self.heads * self.dim_head)
        return self.to_out(out)


class _PredFeedForward(nn.Module):
    def __init__(self, dim: int = 192, mlp_dim: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        h = self.net[0](x) * (1.0 + scale) + shift
        for layer in self.net[1:]:
            h = layer(h)
        return h


class _AdaLNBlock(nn.Module):
    def __init__(self, dim: int = 192, heads: int = 16, dim_head: int = 64, mlp_dim: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = _PredAttn(dim, heads, dim_head, dropout)
        self.mlp = _PredFeedForward(dim, mlp_dim, dropout)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(x, shift_msa, scale_msa)
        x = x + gate_mlp * self.mlp(x, shift_mlp, scale_mlp)
        return x


class _PredTransformer(nn.Module):
    def __init__(self, depth: int = 6, dim: int = 192, heads: int = 16, dim_head: int = 64, mlp_dim: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([_AdaLNBlock(dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)])

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        for blk in self.layers:
            x = blk(x, cond)
        return self.norm(x)


class _LeWMPredictor(nn.Module):
    def __init__(self, num_frames: int = 3, dim: int = 192, depth: int = 6, heads: int = 16, dim_head: int = 64, mlp_dim: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_frames, dim))
        self.transformer = _PredTransformer(depth, dim, heads, dim_head, mlp_dim, dropout)

    def forward(self, z_seq: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        T = z_seq.shape[1]
        x = z_seq + self.pos_embedding[:, :T, :]
        return self.transformer(x, act_emb)


class FrozenLeWM(nn.Module):
    """Exact frozen LeWM (Maes et al., 2026) inference & rollout engine."""

    def __init__(self, ckpt_dir: str, device: str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        with open(f"{ckpt_dir}/config.json") as f:
            self.cfg = json.load(f)

        p_cfg = self.cfg["predictor"]
        a_cfg = self.cfg["action_encoder"]
        proj_cfg = self.cfg["projector"]
        pproj_cfg = self.cfg["pred_proj"]

        self.num_frames = int(p_cfg["num_frames"])
        self.latent_dim = int(proj_cfg["output_dim"])
        self.action_dim = int(a_cfg["input_dim"])

        self.encoder = ViTTinyEncoder(
            hidden_size=192,
            depth=12,
            num_heads=3,
            patch_size=int(self.cfg["encoder"].get("patch_size", 14)),
            image_size=int(self.cfg["encoder"].get("image_size", 224)),
        )
        self.predictor = _LeWMPredictor(
            num_frames=self.num_frames,
            dim=int(p_cfg["hidden_dim"]),
            depth=int(p_cfg["depth"]),
            heads=int(p_cfg["heads"]),
            dim_head=int(p_cfg["dim_head"]),
            mlp_dim=int(p_cfg["mlp_dim"]),
            dropout=float(p_cfg.get("dropout", 0.1)),
        )
        self.action_encoder = _ActionEmbedder(
            input_dim=self.action_dim,
            emb_dim=int(a_cfg["emb_dim"]),
        )
        self.projector = _LeWMMLP(
            input_dim=int(proj_cfg["input_dim"]),
            hidden_dim=int(proj_cfg["hidden_dim"]),
            output_dim=self.latent_dim,
        )
        self.pred_proj = _LeWMMLP(
            input_dim=int(pproj_cfg["input_dim"]),
            hidden_dim=int(pproj_cfg["hidden_dim"]),
            output_dim=self.latent_dim,
        )

        sd = torch.load(f"{ckpt_dir}/weights.pt", map_location="cpu", weights_only=False)
        self.load_state_dict(sd, strict=True)
        self.to(self.device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(
        self,
        images: torch.Tensor,
        hook: Optional[LeWMEraserHook] = None,
        return_cls: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Encode (B, 3, 224, 224) normalized RGB images into SIGReg latent z in R^192."""
        cls = self.encoder(images)
        z = self.projector(cls)
        if hook is not None:
            z = hook.apply(z)
        if return_cls:
            return z, cls
        return z

    @torch.no_grad()
    def predict_next(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        hook: Optional[LeWMEraserHook] = None,
    ) -> torch.Tensor:
        """Predict next latent z_{t+1} given history z_hist (B, T<=3, 192) & act_hist (B, T<=3, A)."""
        act_emb = self.action_encoder(act_hist)
        out = self.predictor(z_hist, act_emb)
        z_next = self.pred_proj(out[:, -1, :])
        if hook is not None:
            z_next = hook.apply(z_next)
        return z_next

    @torch.no_grad()
    def rollout(
        self,
        z_init_hist: torch.Tensor,
        act_seq: torch.Tensor,
        hook: Optional[LeWMEraserHook] = None,
        regime: str = "none",  # "none", "t0", "every_step"
    ) -> torch.Tensor:
        """Autoregressive latent rollout for H steps.

        Args:
            z_init_hist: (B, T0, 192) initial history frames (T0 <= num_frames).
            act_seq: (B, T0 + H - 1, action_dim) actions aligned with z_0, z_1, ..., z_{T0+H-2}.
            hook: optional LeWMEraserHook.
            regime: "none", "t0" (erase initial history frames once), or "every_step" (scrub every prediction).
        Returns:
            preds: (B, H, 192) predicted future latents [z_hat_{T0}, ..., z_hat_{T0+H-1}].
        """
        B, T0, D = z_init_hist.shape
        H = act_seq.shape[1] - T0 + 1
        assert H >= 1

        z_buf = hook.apply(z_init_hist) if (hook is not None and regime in ("t0", "every_step")) else z_init_hist.clone()
        step_hook = hook if regime == "every_step" else None

        preds = []
        for k in range(H):
            ctx_len = min(z_buf.shape[1], self.num_frames)
            z_ctx = z_buf[:, -ctx_len:, :]
            a_end = T0 + k
            a_ctx = act_seq[:, a_end - ctx_len : a_end, :]
            z_next = self.predict_next(z_ctx, a_ctx, hook=step_hook)
            preds.append(z_next)
            z_buf = torch.cat([z_buf, z_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)
