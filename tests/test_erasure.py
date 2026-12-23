"""Unit tests verifying exact mathematical properties of LEACE, SPLICE, nulls, and interchange."""

import numpy as np
from src.erasure import (
    MahalanobisGuard,
    fit_leace,
    fit_sal,
    fit_splice,
    interchange_patch,
    sample_null_erasers,
)


def test_leace_zero_cross_covariance_continuous():
    rng = np.random.default_rng(42)
    n, d, k = 4000, 64, 3
    z = rng.standard_normal((n, k))
    w_true = rng.standard_normal((k, d))
    x = z @ w_true + 0.5 * rng.standard_normal((n, d))

    eraser = fit_leace(x, z, constrain_cov_trace=False)
    x_erased = eraser(x)
    xc = x_erased - x_erased.mean(axis=0)
    zc = z - z.mean(axis=0)
    cov_after = (xc.T @ zc) / (n - 1)
    assert np.linalg.norm(cov_after) < 1e-10, f"Residual cov too high: {np.linalg.norm(cov_after)}"
    assert eraser.rank == k

    # LEACE must have <= MSE distortion than orthogonal SAL
    sal = fit_sal(x, z)
    assert eraser.distortion_mse(x) <= sal.distortion_mse(x) + 1e-10


def test_leace_trace_constraint_prevents_blowup():
    rng = np.random.default_rng(7)
    n, d = 3000, 32
    # Create strongly correlated features where unconstrained oblique LEACE can inflate trace
    base = rng.standard_normal((n, d))
    cov_mix = np.eye(d) + 0.85 * np.ones((d, d))
    x = base @ np.linalg.cholesky(cov_mix).T
    z = (x[:, 0] - 0.5 * x[:, 1])[:, None] + 0.05 * rng.standard_normal((n, 1))

    eraser = fit_leace(x, z, constrain_cov_trace=True)
    assert eraser.trace_ratio <= 1.0 + 1e-7
    x_e = eraser(x)
    cov_after = ((x_e - x_e.mean(0)).T @ (z - z.mean(0))) / (n - 1)
    assert np.linalg.norm(cov_after) < 1e-9


def test_splice_erases_z_and_preserves_y():
    rng = np.random.default_rng(123)
    n, d = 5000, 48
    # Correlated continuous physical variables (e.g., position z and velocity y)
    z = rng.standard_normal((n, 2))
    y = 0.6 * z + 0.8 * rng.standard_normal((n, 2))
    x = z @ rng.standard_normal((2, d)) + y @ rng.standard_normal((2, d)) + 0.3 * rng.standard_normal((n, d))

    splice = fit_splice(x, z_erase=z, y_preserve=y, constrain_cov_trace=False)
    x_s = splice(x)
    xc_orig = x - x.mean(0)
    xc_s = x_s - x_s.mean(0)
    zc = z - z.mean(0)
    yc = y - y.mean(0)

    cov_xz_after = (xc_s.T @ zc) / (n - 1)
    cov_xy_orig = (xc_orig.T @ yc) / (n - 1)
    cov_xy_after = (xc_s.T @ yc) / (n - 1)

    assert np.linalg.norm(cov_xz_after) < 1e-9, f"SPLICE failed to erase Z: {np.linalg.norm(cov_xz_after)}"
    assert np.linalg.norm(cov_xy_after - cov_xy_orig) < 1e-9, (
        f"SPLICE failed to preserve Y: {np.linalg.norm(cov_xy_after - cov_xy_orig)}"
    )


def test_nulls_and_interchange():
    rng = np.random.default_rng(99)
    n, d = 2000, 32
    z = rng.standard_normal((n, 2))
    x = z @ rng.standard_normal((2, d)) + rng.standard_normal((n, d))
    eraser = fit_leace(x, z, constrain_cov_trace=True)

    nulls = sample_null_erasers(x, eraser, n_draws=10, seed=0)
    target_mse = eraser.distortion_mse(x)
    norm_mses = [e.distortion_mse(x) for e in nulls["Rand-Norm"]]
    assert np.allclose(norm_mses, target_mse, rtol=1e-2)

    # Self-interchange must be exact identity
    patched_self = interchange_patch(x[:50], x[:50], eraser)
    assert np.allclose(patched_self, x[:50], atol=1e-10)

    guard = MahalanobisGuard.fit(x)
    assert guard.natural_p95 > guard.natural_median > 0.0
