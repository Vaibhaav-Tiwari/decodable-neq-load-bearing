"""Closed-form concept erasure (LEACE, trace-constrained LEACE, SPLICE),
matched null controls, Mahalanobis manifold guardrails, and interchange patching.

References:
- Belrose et al. (2023/2025), "LEACE: Perfect linear concept erasure in closed form" (arXiv:2306.03819)
- Holstege et al. (NeurIPS 2025), "Preserving Task-Relevant Information Under Linear Concept Removal" (SPLICE, arXiv:2506.10703)
- Shao et al. (EACL 2023), "Gold Doesn't Always Glitter" (SAL, arXiv:2203.07893)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def _pinv_sqrt_psd(cov: np.ndarray, rcond: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric whitening W = (cov^(1/2))^+ and its pseudoinverse W^+ = cov^(1/2)."""
    cov_sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    max_ev = max(float(np.max(eigvals)), 0.0)
    thresh = max(rcond * max_ev, 1e-12)
    mask = eigvals > thresh

    sqrt_ev = np.zeros_like(eigvals)
    inv_sqrt_ev = np.zeros_like(eigvals)
    sqrt_ev[mask] = np.sqrt(eigvals[mask])
    inv_sqrt_ev[mask] = 1.0 / np.sqrt(eigvals[mask])

    w_pinv = (eigvecs * sqrt_ev) @ eigvecs.T
    w = (eigvecs * inv_sqrt_ev) @ eigvecs.T
    return w, w_pinv


def _orth_projector(mat: np.ndarray, rcond: float = 1e-6) -> Tuple[np.ndarray, int]:
    """Return orthogonal projection matrix onto colsp(mat) and its numerical rank."""
    if mat.ndim == 1:
        mat = mat[:, None]
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((mat.shape[0], mat.shape[0]), dtype=mat.dtype), 0
    rank = int(np.sum(s > rcond * s[0]))
    if rank == 0:
        return np.zeros((mat.shape[0], mat.shape[0]), dtype=mat.dtype), 0
    u_r = u[:, :rank]
    return u_r @ u_r.T, rank


@dataclass
class LinearEraser:
    """Affine concept eraser r(x) = (x - mean_x) @ P.T + mean_x."""

    proj: np.ndarray  # (d, d)
    mean_x: np.ndarray  # (d,)
    rank: int
    method: str
    trace_ratio: float
    alpha_sal_blend: float = 1.0  # 1.0 = pure LEACE, 0.0 = pure orthogonal SAL

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_x) @ self.proj.T + self.mean_x

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self(x)

    def distortion_mse(self, x: np.ndarray) -> float:
        x_erased = self(x)
        return float(np.mean(np.sum((x_erased - x) ** 2, axis=-1)))


def fit_sal(x: np.ndarray, z: np.ndarray, rcond: float = 1e-6) -> LinearEraser:
    """Orthogonal Spectral Attribute Removal (SAL): Q = I - P_{colsp(Sigma_XZ)}."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    n, d = x.shape
    mean_x = x.mean(axis=0)
    xc = x - mean_x
    zc = z - z.mean(axis=0)
    sigma_xz = (xc.T @ zc) / max(n - 1, 1)
    p_xz, rank = _orth_projector(sigma_xz, rcond=rcond)
    q_sal = np.eye(d, dtype=np.float64) - p_xz

    sigma_xx = (xc.T @ xc) / max(n - 1, 1)
    tr_orig = float(np.trace(sigma_xx))
    tr_new = float(np.trace(q_sal @ sigma_xx @ q_sal.T))
    return LinearEraser(
        proj=q_sal,
        mean_x=mean_x,
        rank=rank,
        method="SAL",
        trace_ratio=tr_new / max(tr_orig, 1e-12),
        alpha_sal_blend=0.0,
    )


def fit_leace(
    x: np.ndarray,
    z: np.ndarray,
    constrain_cov_trace: bool = True,
    rcond: float = 1e-6,
) -> LinearEraser:
    """Closed-form LEACE (Belrose et al., 2023/2025, Eq. 1 & App. H).

    Minimizes E[||P X + b - X||_M^2] for all PSD M subject to Cov(PX + b, Z) = 0.
    If constrain_cov_trace=True and tr(P Sigma_XX P^T) > tr(Sigma_XX), finds the
    largest alpha in [0, 1] such that P' = alpha * P + (1 - alpha) * Q_SAL satisfies
    tr(P' Sigma_XX P'^T) <= tr(Sigma_XX) while remaining exactly linearly guarded.
    """
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    n, d = x.shape
    mean_x = x.mean(axis=0)
    xc = x - mean_x
    zc = z - z.mean(axis=0)

    sigma_xx = (xc.T @ xc) / max(n - 1, 1)
    sigma_xz = (xc.T @ zc) / max(n - 1, 1)

    w, w_pinv = _pinv_sqrt_psd(sigma_xx, rcond=rcond)
    p_w_xz, rank = _orth_projector(w @ sigma_xz, rcond=rcond)
    p_leace = np.eye(d, dtype=np.float64) - w_pinv @ p_w_xz @ w

    tr_orig = float(np.trace(sigma_xx))
    tr_p = float(np.trace(p_leace @ sigma_xx @ p_leace.T))
    alpha = 1.0
    proj = p_leace

    if constrain_cov_trace and tr_p > tr_orig + 1e-10:
        # Convex blend P(a) = a * P + (1 - a) * Q_SAL = Q + a * (P - Q)
        # Note P(a) Sigma_XZ = 0 for all a because both P and Q annihilate Sigma_XZ.
        sal = fit_sal(x, z, rcond=rcond)
        q = sal.proj
        delta = p_leace - q
        # tr((Q + a D) S (Q + a D)^T) = c + b*a + a_coeff*a^2 <= tr_orig
        a_coeff = float(np.trace(delta @ sigma_xx @ delta.T))
        b_coeff = 2.0 * float(np.trace(q @ sigma_xx @ delta.T))
        c_coeff = float(np.trace(q @ sigma_xx @ q.T)) - tr_orig
        if a_coeff > 1e-12:
            disc = max(b_coeff * b_coeff - 4.0 * a_coeff * c_coeff, 0.0)
            root = (-b_coeff + np.sqrt(disc)) / (2.0 * a_coeff)
            alpha = float(np.clip(root, 0.0, 1.0))
        else:
            alpha = 0.0
        proj = alpha * p_leace + (1.0 - alpha) * q
        tr_p = float(np.trace(proj @ sigma_xx @ proj.T))

    return LinearEraser(
        proj=proj,
        mean_x=mean_x,
        rank=rank,
        method="LEACE_constrained" if (constrain_cov_trace and alpha < 1.0) else "LEACE",
        trace_ratio=tr_p / max(tr_orig, 1e-12),
        alpha_sal_blend=alpha,
    )


def fit_splice(
    x: np.ndarray,
    z_erase: np.ndarray,
    y_preserve: np.ndarray,
    constrain_cov_trace: bool = True,
    rcond: float = 1e-6,
) -> LinearEraser:
    """Closed-form covariance-preserving linear concept erasure (SPLICE / Holstege et al., NeurIPS 2025).

    Finds the minimum-distortion affine map P = I - A satisfying:
      (1) Cov(P X, Z_erase) = 0     <=> A Sigma_XZ = Sigma_XZ
      (2) Cov(P X, Y_preserve) = Cov(X, Y_preserve) <=> A Sigma_XY = 0

    Solved in whitened coordinates U = W X (so E[U U^T] = I_r):
      Let M_Z = W Sigma_XZ, M_Y = W Sigma_XY.
      In whitened space, we need minimal Frobenius-norm B such that:
        B M_Z = M_Z   and   B M_Y = 0.
      Equivalently, B acts as identity on colsp(M_Z) projected orthogonal to colsp(M_Y)
      and vanishes on colsp(M_Y):
        Let Q_Y = I - P_{colsp(M_Y)}, and let M_Z_perp = Q_Y M_Z.
        Then B = M_Z (M_Z_perp)^+ Q_Y satisfies B M_Y = 0 and B M_Z = M_Z
        whenever colsp(M_Z) and colsp(M_Y) have trivial intersection (exact feasibility).
      Mapping back: P = I - W^+ B W.
    """
    x = np.asarray(x, dtype=np.float64)
    z_erase = np.asarray(z_erase, dtype=np.float64)
    y_preserve = np.asarray(y_preserve, dtype=np.float64)
    if z_erase.ndim == 1:
        z_erase = z_erase[:, None]
    if y_preserve.ndim == 1:
        y_preserve = y_preserve[:, None]

    n, d = x.shape
    mean_x = x.mean(axis=0)
    xc = x - mean_x
    zc = z_erase - z_erase.mean(axis=0)
    yc = y_preserve - y_preserve.mean(axis=0)

    sigma_xx = (xc.T @ xc) / max(n - 1, 1)
    sigma_xz = (xc.T @ zc) / max(n - 1, 1)
    sigma_xy = (xc.T @ yc) / max(n - 1, 1)

    w, w_pinv = _pinv_sqrt_psd(sigma_xx, rcond=rcond)
    m_z = w @ sigma_xz
    m_y = w @ sigma_xy

    p_y, _ = _orth_projector(m_y, rcond=rcond)
    q_y = np.eye(d, dtype=np.float64) - p_y
    m_z_perp = q_y @ m_z

    # Pseudoinverse of M_Z_perp
    m_z_perp_pinv = np.linalg.pinv(m_z_perp, rcond=rcond)
    b_white = m_z @ m_z_perp_pinv @ q_y
    p_splice = np.eye(d, dtype=np.float64) - w_pinv @ b_white @ w

    _, rank_z = _orth_projector(m_z_perp, rcond=rcond)
    tr_orig = float(np.trace(sigma_xx))
    tr_p = float(np.trace(p_splice @ sigma_xx @ p_splice.T))
    alpha = 1.0

    if constrain_cov_trace and tr_p > tr_orig + 1e-10:
        # Blend toward LEACE (which also satisfies Cov(PX, Z)=0) or SAL if needed
        leace = fit_leace(x, z_erase, constrain_cov_trace=True, rcond=rcond)
        q = leace.proj
        delta = p_splice - q
        a_coeff = float(np.trace(delta @ sigma_xx @ delta.T))
        b_coeff = 2.0 * float(np.trace(q @ sigma_xx @ delta.T))
        c_coeff = float(np.trace(q @ sigma_xx @ q.T)) - tr_orig
        if a_coeff > 1e-12:
            disc = max(b_coeff * b_coeff - 4.0 * a_coeff * c_coeff, 0.0)
            root = (-b_coeff + np.sqrt(disc)) / (2.0 * a_coeff)
            alpha = float(np.clip(root, 0.0, 1.0))
        else:
            alpha = 0.0
        p_splice = alpha * p_splice + (1.0 - alpha) * q
        tr_p = float(np.trace(p_splice @ sigma_xx @ p_splice.T))

    return LinearEraser(
        proj=p_splice,
        mean_x=mean_x,
        rank=rank_z,
        method="SPLICE",
        trace_ratio=tr_p / max(tr_orig, 1e-12),
        alpha_sal_blend=alpha,
    )


def sample_null_erasers(
    x_fit: np.ndarray,
    ref_eraser: LinearEraser,
    n_draws: int = 50,
    seed: int = 0,
) -> dict[str, list[LinearEraser]]:
    """Generate three matched null baselines for a reference concept eraser:
    1. Rand-Rank: n_draws random orthogonal projections of rank k = ref_eraser.rank
    2. Rand-Norm: n_draws random projections scaled so E||r(X) - X||^2 matches ref_eraser
    3. Rand-PCA:  n_draws random projections sampled within the variance/eigenvalue band
                  matched to the variance removed by ref_eraser.
    """
    rng = np.random.default_rng(seed)
    x_fit = np.asarray(x_fit, dtype=np.float64)
    n, d = x_fit.shape
    mean_x = x_fit.mean(axis=0)
    xc = x_fit - mean_x
    sigma_xx = (xc.T @ xc) / max(n - 1, 1)
    k = max(ref_eraser.rank, 1)
    target_mse = ref_eraser.distortion_mse(x_fit)

    # Eigendecomposition for PCA-spectrum-matched null
    eigvals, eigvecs = np.linalg.eigh(0.5 * (sigma_xx + sigma_xx.T))
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    # Identify PCA band whose average per-dim variance matches target_mse / k
    per_dim_var = target_mse / k
    band_size = min(max(4 * k, 16), d)
    center_idx = int(np.argmin(np.abs(eigvals - per_dim_var)))
    lo = max(0, center_idx - band_size // 2)
    hi = min(d, lo + band_size)
    lo = max(0, hi - band_size)
    band_basis = eigvecs[:, lo:hi]  # (d, band_size)

    rand_rank: list[LinearEraser] = []
    rand_norm: list[LinearEraser] = []
    rand_pca: list[LinearEraser] = []

    def _contraction_matching_mse(basis: np.ndarray) -> Tuple[np.ndarray, int]:
        """Build a PSD contraction P = I - sum_{j<m} q_j q_j^T - gamma q_m q_m^T
        matching E|| (P - I)(X - mu) ||^2 == target_mse exactly without reflection."""
        col_vars = np.mean((xc @ basis) ** 2, axis=0)
        cum = np.cumsum(col_vars)
        if cum[-1] >= target_mse:
            idx = int(np.searchsorted(cum, target_mse))
            prev_var = float(cum[idx - 1]) if idx > 0 else 0.0
            rem = max(target_mse - prev_var, 0.0)
            gamma = float(np.sqrt(rem / max(col_vars[idx], 1e-15)))
            gamma = float(np.clip(gamma, 0.0, 1.0))
            p = np.eye(d, dtype=np.float64)
            if idx > 0:
                u_full = basis[:, :idx]
                p -= u_full @ u_full.T
            q_last = basis[:, idx : idx + 1]
            p -= gamma * (q_last @ q_last.T)
            return p, idx + 1
        scale = float(np.sqrt(target_mse / max(float(cum[-1]), 1e-12)))
        p = np.eye(d, dtype=np.float64) - scale * (basis @ basis.T)
        return p, basis.shape[1]

    for _ in range(n_draws):
        # 1. Rand-Rank: Haar-random rank-k orthogonal projection
        g_full = rng.standard_normal((d, d))
        q_full, _ = np.linalg.qr(g_full)
        q_orth = q_full[:, :k]
        p_rank = np.eye(d) - q_orth @ q_orth.T
        rand_rank.append(
            LinearEraser(
                proj=p_rank,
                mean_x=mean_x,
                rank=k,
                method="Rand-Rank",
                trace_ratio=float(np.trace(p_rank @ sigma_xx @ p_rank.T) / max(np.trace(sigma_xx), 1e-12)),
            )
        )

        # 2. Rand-Norm: Haar-random PSD contraction matching exact distortion_mse
        p_norm, eff_rank = _contraction_matching_mse(q_full)
        rand_norm.append(
            LinearEraser(
                proj=p_norm,
                mean_x=mean_x,
                rank=eff_rank,
                method="Rand-Norm",
                trace_ratio=float(np.trace(p_norm @ sigma_xx @ p_norm.T) / max(np.trace(sigma_xx), 1e-12)),
            )
        )

        # 3. Rand-PCA: strictly rank-k random subspace inside variance-matched PCA eigenband
        g_band = rng.standard_normal((band_basis.shape[1], k))
        q_b, _ = np.linalg.qr(g_band)
        u_pca = band_basis @ q_b  # (d, k), orthonormal columns
        pca_mse = float(np.mean(np.sum((xc @ u_pca) ** 2, axis=-1)))
        pca_scale = float(np.clip(np.sqrt(target_mse / max(pca_mse, 1e-12)), 0.0, 1.0))
        p_pca = np.eye(d) - pca_scale * (u_pca @ u_pca.T)
        rand_pca.append(
            LinearEraser(
                proj=p_pca,
                mean_x=mean_x,
                rank=k,
                method="Rand-PCA",
                trace_ratio=float(np.trace(p_pca @ sigma_xx @ p_pca.T) / max(np.trace(sigma_xx), 1e-12)),
            )
        )

    return {"Rand-Rank": rand_rank, "Rand-Norm": rand_norm, "Rand-PCA": rand_pca}


@dataclass
class MahalanobisGuard:
    """Tracks Mahalanobis distance to natural latent distribution N(mu, Sigma)."""

    mean: np.ndarray
    inv_cov: np.ndarray
    natural_p95: float
    natural_median: float

    @classmethod
    def fit(cls, x_fit: np.ndarray, reg: float = 1e-4) -> "MahalanobisGuard":
        x_fit = np.asarray(x_fit, dtype=np.float64)
        mean = x_fit.mean(axis=0)
        xc = x_fit - mean
        cov = (xc.T @ xc) / max(len(x_fit) - 1, 1)
        d = cov.shape[0]
        cov_reg = 0.5 * (cov + cov.T) + reg * np.trace(cov) / d * np.eye(d)
        inv_cov = np.linalg.pinv(cov_reg, rcond=1e-6)
        dists = np.sqrt(np.maximum(np.sum((xc @ inv_cov) * xc, axis=-1), 0.0))
        return cls(
            mean=mean,
            inv_cov=inv_cov,
            natural_p95=float(np.percentile(dists, 95)),
            natural_median=float(np.median(dists)),
        )

    def distances(self, x: np.ndarray) -> np.ndarray:
        xc = np.asarray(x, dtype=np.float64) - self.mean
        return np.sqrt(np.maximum(np.sum((xc @ self.inv_cov) * xc, axis=-1), 0.0))


def interchange_patch(
    x_base: np.ndarray,
    x_donor: np.ndarray,
    eraser: LinearEraser,
) -> np.ndarray:
    """In-distribution counterfactual interchange along the concept subspace:
    keeps base orthogonal component P(x_base - mu) and transplants donor concept component
    (I - P)(x_donor - mu). Note: if x_donor == x_base, recovers x_base exactly.
    """
    p = eraser.proj
    mu = eraser.mean_x
    base_perp = (x_base - mu) @ p.T
    donor_para = (x_donor - mu) @ (np.eye(p.shape[0]) - p).T
    return base_perp + donor_para + mu
