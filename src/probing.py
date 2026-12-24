"""Linear, nonlinear, and selectivity probing utilities for world model latents.

Enforces strict episode-ID held-out splitting (never frame-level random splits)
to prevent temporal-autocorrelation leakage across train and test trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def split_by_episode_id(
    episode_ids: np.ndarray,
    train_frac: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (train_mask, test_mask) partitioned by unique episode IDs."""
    ep_ids = np.asarray(episode_ids)
    unique_eps = np.unique(ep_ids)
    if len(unique_eps) < 2:
        raise ValueError("Need at least 2 unique episodes for an episode-ID split.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_eps)
    n_train = max(1, int(round(len(unique_eps) * train_frac)))
    n_train = min(n_train, len(unique_eps) - 1)
    train_eps = set(perm[:n_train].tolist())
    train_mask = np.isin(ep_ids, list(train_eps))
    test_mask = ~train_mask
    return train_mask, test_mask


@dataclass
class LinearProbeResult:
    r2: float
    r2_per_dim: List[float]
    mse: float
    best_alpha: float


def fit_ridge_probe(
    Z_train: np.ndarray,
    Y_train: np.ndarray,
    Z_test: np.ndarray,
    Y_test: np.ndarray,
    alphas: Optional[np.ndarray] = None,
) -> LinearProbeResult:
    """Fit a standardized RidgeCV linear probe and evaluate on held-out episodes."""
    Z_tr = np.asarray(Z_train, dtype=np.float64)
    Z_te = np.asarray(Z_test, dtype=np.float64)
    Y_tr = np.asarray(Y_train, dtype=np.float64)
    Y_te = np.asarray(Y_test, dtype=np.float64)
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
        Y_te = Y_te[:, None]

    if alphas is None:
        alphas = np.logspace(-4, 5, 19)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=alphas)),
    ])
    pipe.fit(Z_tr, Y_tr)
    Y_pred = pipe.predict(Z_te)
    if Y_pred.ndim == 1:
        Y_pred = Y_pred[:, None]

    r2_dims = [float(r2_score(Y_te[:, j], Y_pred[:, j])) for j in range(Y_te.shape[1])]
    r2_overall = float(np.mean(r2_dims))
    mse = float(np.mean((Y_te - Y_pred) ** 2))
    best_alpha = float(pipe.named_steps["ridge"].alpha_)
    return LinearProbeResult(
        r2=r2_overall,
        r2_per_dim=r2_dims,
        mse=mse,
        best_alpha=best_alpha,
    )


@dataclass
class NonlinearProbeResult:
    r2_mlp: float
    r2_rbf: float
    r2_quad: float
    r2_max: float


def fit_nonlinear_probes(
    Z_train: np.ndarray,
    Y_train: np.ndarray,
    Z_test: np.ndarray,
    Y_test: np.ndarray,
    seed: int = 42,
    max_kernel_samples: int = 2500,
    quad_pca_dims: int = 32,
) -> NonlinearProbeResult:
    """Post-erasure nonlinear decodability audit (MLP, RBF KernelRidge, Quadratic)."""
    Z_tr = np.asarray(Z_train, dtype=np.float64)
    Z_te = np.asarray(Z_test, dtype=np.float64)
    Y_tr = np.asarray(Y_train, dtype=np.float64)
    Y_te = np.asarray(Y_test, dtype=np.float64)
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
        Y_te = Y_te[:, None]

    x_scaler = StandardScaler()
    X_tr = x_scaler.fit_transform(Z_tr)
    X_te = x_scaler.transform(Z_te)

    y_scaler = StandardScaler()
    Ys_tr = y_scaler.fit_transform(Y_tr)
    Ys_te = y_scaler.transform(Y_te)

    # 1. 2-layer MLP probe
    mlp_target = Ys_tr.ravel() if Ys_tr.shape[1] == 1 else Ys_tr
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=1e-3,
        batch_size=min(256, max(32, len(X_tr) // 10)),
        learning_rate_init=1e-3,
        max_iter=150,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=12,
        random_state=seed,
    )
    mlp.fit(X_tr, mlp_target)
    pred_mlp = mlp.predict(X_te)
    if pred_mlp.ndim == 1:
        pred_mlp = pred_mlp[:, None]
    r2_mlp = float(np.mean([r2_score(Ys_te[:, j], pred_mlp[:, j]) for j in range(Ys_te.shape[1])]))

    # 2. RBF KernelRidge probe (subsampled if large for laptop memory/speed)
    rng = np.random.default_rng(seed)
    if len(X_tr) > max_kernel_samples:
        idx = rng.choice(len(X_tr), size=max_kernel_samples, replace=False)
        Xk_tr, Yk_tr = X_tr[idx], Ys_tr[idx]
    else:
        Xk_tr, Yk_tr = X_tr, Ys_tr
    krr = KernelRidge(alpha=1.0, kernel="rbf", gamma=1.0 / max(1, X_tr.shape[1]))
    krr.fit(Xk_tr, Yk_tr)
    pred_rbf = krr.predict(X_te)
    if pred_rbf.ndim == 1:
        pred_rbf = pred_rbf[:, None]
    r2_rbf = float(np.mean([r2_score(Ys_te[:, j], pred_rbf[:, j]) for j in range(Ys_te.shape[1])]))

    # 3. Quadratic probe on top PCA components (tests Quirke & Belrose 2025 2nd-order leakage)
    n_pca = min(quad_pca_dims, X_tr.shape[1], X_tr.shape[0] - 1)
    quad_pipe = Pipeline([
        ("pca", PCA(n_components=n_pca, random_state=seed)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-2, 5, 15))),
    ])
    quad_pipe.fit(X_tr, Ys_tr)
    pred_quad = quad_pipe.predict(X_te)
    if pred_quad.ndim == 1:
        pred_quad = pred_quad[:, None]
    r2_quad = float(np.mean([r2_score(Ys_te[:, j], pred_quad[:, j]) for j in range(Ys_te.shape[1])]))

    return NonlinearProbeResult(
        r2_mlp=r2_mlp,
        r2_rbf=r2_rbf,
        r2_quad=r2_quad,
        r2_max=float(max(r2_mlp, r2_rbf, r2_quad)),
    )


def _permute_targets_by_episode(
    Y: np.ndarray,
    episode_ids: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create an autocorrelation-matched control target by permuting whole episodes.

    Each episode's latent sequence is paired with a different random episode's
    physical-state trajectory (resampled/tiled if lengths differ), preserving
    exact marginal distributions and temporal autocorrelation while destroying
    true state-latent alignment.
    """
    ep_ids = np.asarray(episode_ids)
    unique_eps = np.unique(ep_ids)
    n_eps = len(unique_eps)
    if n_eps < 2:
        raise ValueError("Need at least 2 episodes for episode-permuted control.")

    # Generate a derangement (no episode paired with itself)
    perm = np.arange(n_eps)
    for _ in range(20):
        cand = rng.permutation(n_eps)
        if not np.any(cand == perm):
            perm = cand
            break
    else:
        perm = np.roll(perm, 1)

    Y_out = np.empty_like(Y)
    ep_slices = {ep: np.where(ep_ids == ep)[0] for ep in unique_eps}
    for i, ep in enumerate(unique_eps):
        dst_idx = ep_slices[ep]
        src_idx = ep_slices[unique_eps[perm[i]]]
        if len(src_idx) == len(dst_idx):
            Y_out[dst_idx] = Y[src_idx]
        else:
            # Linear index mapping preserving smooth trajectory shape
            mapped = np.linspace(0, len(src_idx) - 1, len(dst_idx)).round().astype(int)
            Y_out[dst_idx] = Y[src_idx[mapped]]
    return Y_out


@dataclass
class SelectivityResult:
    r2_real: float
    r2_control_mean: float
    r2_control_std: float
    selectivity: float


def hewitt_liang_selectivity(
    Z_train: np.ndarray,
    Y_train: np.ndarray,
    Z_test: np.ndarray,
    Y_test: np.ndarray,
    ep_ids_train: np.ndarray,
    ep_ids_test: np.ndarray,
    n_draws: int = 10,
    seed: int = 42,
) -> SelectivityResult:
    """Compute Hewitt-Liang selectivity S(v) = R2_real(v) - E[R2_ctrl(v)]."""
    real = fit_ridge_probe(Z_train, Y_train, Z_test, Y_test)
    rng = np.random.default_rng(seed)
    ctrl_r2s: List[float] = []
    for _ in range(n_draws):
        Y_tr_ctrl = _permute_targets_by_episode(Y_train, ep_ids_train, rng)
        Y_te_ctrl = _permute_targets_by_episode(Y_test, ep_ids_test, rng)
        res = fit_ridge_probe(Z_train, Y_tr_ctrl, Z_test, Y_te_ctrl)
        # Clip negative control R2 at 0 so selectivity is never artificially inflated
        ctrl_r2s.append(max(0.0, res.r2))

    ctrl_mean = float(np.mean(ctrl_r2s))
    ctrl_std = float(np.std(ctrl_r2s, ddof=1)) if len(ctrl_r2s) > 1 else 0.0
    return SelectivityResult(
        r2_real=real.r2,
        r2_control_mean=ctrl_mean,
        r2_control_std=ctrl_std,
        selectivity=float(real.r2 - ctrl_mean),
    )


def cross_concept_preservation_matrix(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    concepts_train: Dict[str, np.ndarray],
    concepts_test: Dict[str, np.ndarray],
    erasers: Dict[str, object],
) -> Dict[str, Dict[str, float]]:
    """Evaluate linear R^2(v_i | r_{v_j}(z)) for every (erased v_j, probed v_i) pair.

    Args:
        erasers: dict mapping erased concept name v_j -> fitted eraser with `.transform(Z)`.
    Returns:
        matrix[erased_v_j][probed_v_i] = held-out linear R^2.
    """
    matrix: Dict[str, Dict[str, float]] = {}
    for erased_name, eraser in erasers.items():
        Z_tr_er = eraser.transform(Z_train)
        Z_te_er = eraser.transform(Z_test)
        row: Dict[str, float] = {}
        for probed_name in concepts_test:
            res = fit_ridge_probe(
                Z_tr_er,
                concepts_train[probed_name],
                Z_te_er,
                concepts_test[probed_name],
            )
            row[probed_name] = res.r2
        matrix[erased_name] = row
    return matrix


def cross_concept_preservation_matrix_frozen(
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    concepts_train: Dict[str, np.ndarray],
    concepts_test: Dict[str, np.ndarray],
    erasers: Dict[str, object],
) -> Dict[str, Dict[str, float]]:
    """Evaluate FROZEN clean linear probes on erased latents (Holstege et al., NeurIPS 2025).

    Fits each concept's ridge probe once on clean Z_train, then evaluates that frozen
    readout on eraser.transform(Z_test) so SPLINCE's range preservation is tested
    without Theorem-2 re-fitting equivalence.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score

    frozen_probes = {}
    for cname in concepts_train:
        y_tr = concepts_train[cname]
        if y_tr.ndim == 1:
            y_tr = y_tr[:, None]
        reg = RidgeCV(alphas=np.logspace(-4, 4, 17)).fit(Z_train, y_tr)
        frozen_probes[cname] = reg

    matrix: Dict[str, Dict[str, float]] = {}
    for erased_name, eraser in erasers.items():
        Z_te_er = eraser.transform(Z_test)
        row: Dict[str, float] = {}
        for probed_name, reg in frozen_probes.items():
            y_te = concepts_test[probed_name]
            if y_te.ndim == 1:
                y_te = y_te[:, None]
            pred = reg.predict(Z_te_er)
            row[probed_name] = float(r2_score(y_te, pred))
        matrix[erased_name] = row
    return matrix
