"""Exact inference wrapper for frozen DINO-WM PushT (facebook/jepa-wms).

Combines frozen DINOv2 ViT-S/14 (timm, 256 spatial patches x 384 dim) with the
official 6-layer frame-causal ViT predictor, action_encoder, and proprio_encoder
loaded from dino_wm_pusht.pth.tar with strict=True. Supports channel-wise linear
concept erasure P in R^{384x384} applied across all 256 visual patch tokens under
Regime 1 (t0-only) and Regime 2 (every-step scrubbing).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DINOWMEraserHook:
    proj: torch.Tensor  # (384, 384) float32
    mean: torch.Tensor  # (384,) float32

    def apply(self, patches: torch.Tensor) -> torch.Tensor:
        """Apply channel-wise affine erasure across all spatial patch tokens (..., P, 384)."""
        return (patches - self.mean) @ self.proj.T + self.mean


class _DinoWMAttn(nn.Module):
    def __init__(self, dim: int = 414, heads: int = 16, dim_head: int = 64, max_tokens: int = 1024) -> None:
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(0.0))
        self.register_buffer("bias", torch.zeros(1, 1, max_tokens, max_tokens))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        h = self.norm(x)
        qkv = self.to_qkv(h).chunk(3, dim=-1)
        q, k, v = [t.view(B, N, self.heads, self.dim_head).transpose(1, 2) for t in qkv]
        mask = self.bias[:, :, :N, :N].bool()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, N, self.heads * self.dim_head)
        return self.to_out(out)


class _DinoWMMLP(nn.Module):
    def __init__(self, dim: int = 414, mlp_dim: int = 2048) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(0.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DinoWMTransformer(nn.Module):
    def __init__(self, depth: int = 6, dim: int = 414, heads: int = 16, dim_head: int = 64, mlp_dim: int = 2048, max_tokens: int = 1024) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                _DinoWMAttn(dim, heads, dim_head, max_tokens),
                _DinoWMMLP(dim, mlp_dim),
            ])
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, mlp in self.layers:
            x = x + attn(x)
            x = x + mlp(x)
        return self.norm(x)


class _DinoWMPredictor(nn.Module):
    def __init__(self, max_tokens: int = 1024, dim: int = 414, depth: int = 6, heads: int = 16, dim_head: int = 64, mlp_dim: int = 2048) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_tokens, dim))
        self.transformer = _DinoWMTransformer(depth, dim, heads, dim_head, mlp_dim, max_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[1]
        return self.transformer(x + self.pos_embedding[:, :N, :])


class _PatchEmbed1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.patch_embed = nn.Conv1d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_ch) -> (B, T, out_ch)
        return self.patch_embed(x.transpose(1, 2)).transpose(1, 2)


def _strip_module(sd: dict) -> dict:
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}


class FrozenDINOWM(nn.Module):
    """Exact frozen DINO-WM (Zhou et al., ICML 2025) inference & rollout engine."""

    def __init__(self, ckpt_path: str, device: str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        self.visual_dim = 384
        self.num_patches = 256  # 16x16 for 224x224 patch 14
        self.proprio_emb_dim = 20
        self.action_emb_dim = 10
        self.total_dim = self.visual_dim + self.proprio_emb_dim + self.action_emb_dim  # 414
        self.num_hist = 3  # max 4 frames (1024 tokens) in pos_embedding, typical T0=3

        # Frozen DINOv2 ViT-S/14 visual encoder
        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=224,
            num_classes=0,
        )

        self.predictor = _DinoWMPredictor(max_tokens=1024, dim=self.total_dim, depth=6, heads=16, dim_head=64, mlp_dim=2048)
        self.action_encoder = _PatchEmbed1D(10, 10)
        self.proprio_encoder = _PatchEmbed1D(4, 20)

        self.predictor.load_state_dict(_strip_module(ckpt["predictor"]), strict=True)
        self.action_encoder.load_state_dict(_strip_module(ckpt["action_encoder"]), strict=True)
        self.proprio_encoder.load_state_dict(_strip_module(ckpt["proprio_encoder"]), strict=True)

        self.to(self.device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_images(
        self,
        images: torch.Tensor,
        hook: Optional[DINOWMEraserHook] = None,
    ) -> torch.Tensor:
        """Encode (B, 3, 224, 224) normalized RGB images into (B, 256, 384) spatial patch tokens."""
        feats = self.backbone.forward_features(images)  # (B, 257, 384)
        patches = feats[:, 1:, :]  # drop [CLS], keep 256 spatial patches
        if hook is not None:
            patches = hook.apply(patches)
        return patches

    @torch.no_grad()
    def predict_next(
        self,
        patches_hist: torch.Tensor,  # (B, T, 256, 384)
        proprio_hist: torch.Tensor,  # (B, T, 4)
        act_hist: torch.Tensor,      # (B, T, 10)
        hook: Optional[DINOWMEraserHook] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next frame's visual patches (B, 256, 384) and proprio emb (B, 20)."""
        B, T, P, D = patches_hist.shape
        p_emb = self.proprio_encoder(proprio_hist)  # (B, T, 20)
        a_emb = self.action_encoder(act_hist)       # (B, T, 10)

        p_rep = p_emb.unsqueeze(2).expand(B, T, P, self.proprio_emb_dim)
        a_rep = a_emb.unsqueeze(2).expand(B, T, P, self.action_emb_dim)
        tokens = torch.cat([patches_hist, p_rep, a_rep], dim=-1).reshape(B, T * P, self.total_dim)

        out = self.predictor(tokens).reshape(B, T, P, self.total_dim)
        last = out[:, -1, :, :]  # (B, 256, 414)
        next_patches = last[:, :, : self.visual_dim]
        next_proprio_emb = last[:, :, self.visual_dim : self.visual_dim + self.proprio_emb_dim].mean(dim=1)
        if hook is not None:
            next_patches = hook.apply(next_patches)
        return next_patches, next_proprio_emb

    @torch.no_grad()
    def rollout_visual(
        self,
        patches_init: torch.Tensor,  # (B, T0, 256, 384)
        proprio_init: torch.Tensor,  # (B, T0, 4)
        act_seq: torch.Tensor,       # (B, T0 + H - 1, 10)
        hook: Optional[DINOWMEraserHook] = None,
        regime: str = "none",
    ) -> torch.Tensor:
        """Autoregressive H-step visual rollout returning (B, H, 256, 384)."""
        B, T0, P, D = patches_init.shape
        H = act_seq.shape[1] - T0 + 1
        assert H >= 1

        p_buf = hook.apply(patches_init) if (hook is not None and regime in ("t0", "every_step")) else patches_init.clone()
        prop_emb_buf = self.proprio_encoder(proprio_init)  # (B, T0, 20)
        step_hook = hook if regime == "every_step" else None

        preds = []
        for k in range(H):
            ctx = min(p_buf.shape[1], self.num_hist)
            p_ctx = p_buf[:, -ctx:, :, :]
            prop_ctx = prop_emb_buf[:, -ctx:, :]
            a_end = T0 + k
            a_ctx = self.action_encoder(act_seq[:, a_end - ctx : a_end, :])

            p_rep = prop_ctx.unsqueeze(2).expand(B, ctx, P, self.proprio_emb_dim)
            a_rep = a_ctx.unsqueeze(2).expand(B, ctx, P, self.action_emb_dim)
            tokens = torch.cat([p_ctx, p_rep, a_rep], dim=-1).reshape(B, ctx * P, self.total_dim)
            out = self.predictor(tokens).reshape(B, ctx, P, self.total_dim)[:, -1, :, :]

            next_p = out[:, :, : self.visual_dim]
            next_prop = out[:, :, self.visual_dim : self.visual_dim + self.proprio_emb_dim].mean(dim=1)
            if step_hook is not None:
                next_p = step_hook.apply(next_p)
            preds.append(next_p)
            p_buf = torch.cat([p_buf, next_p.unsqueeze(1)], dim=1)
            prop_emb_buf = torch.cat([prop_emb_buf, next_prop.unsqueeze(1)], dim=1)

        return torch.stack(preds, dim=1)
