"""Statistical aggregation, Causal Effect Size (CES), and 4-quadrant taxonomy.

Implements Agarwal et al. (rliable) Interquartile Mean (IQM), stratified
bootstrap 95% confidence intervals, Probability of Improvement P(X > Y),
and matched-null Causal Effect Size (CES).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


def iqm(values: Sequence[float]) -> float:
    """Interquartile Mean (mean of the middle 50% of values)."""
    arr = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = len(arr)
    if n == 0:
        return float("nan")
    if n < 4:
        return float(np.mean(arr))
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    if hi <= lo:
        return float(np.mean(arr))
    return float(np.mean(arr[lo:hi]))


@dataclass
class BootstrapCI:
    point: float
    ci_low: float
    ci_high: float
    n: int


def bootstrap_iqm_ci(
    values: Sequence[float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute IQM and percentile bootstrap (1 - alpha) CI."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = len(arr)
    if n == 0:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0)
    point = iqm(arr)
    if n == 1:
        return BootstrapCI(point, point, point, 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = arr[idx]
    samples.sort(axis=1)
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    boot_iqms = np.mean(samples[:, lo:hi], axis=1) if hi > lo else np.mean(samples, axis=1)
    ci_low, ci_high = np.quantile(boot_iqms, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(point=point, ci_low=float(ci_low), ci_high=float(ci_high), n=n)


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute sample mean and percentile bootstrap (1 - alpha) CI."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = len(arr)
    if n == 0:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), 0)
    point = float(np.mean(arr))
    if n == 1:
        return BootstrapCI(point, point, point, 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(point=point, ci_low=float(ci_low), ci_high=float(ci_high), n=n)


def probability_of_improvement(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Mann-Whitney P(X > Y) + 0.5 * P(X == Y) with bootstrap CI."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()

    def _poi(u: np.ndarray, v: np.ndarray) -> float:
        diff = u[:, None] - v[None, :]
        return float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))

    point = _poi(ax, ay)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ux = ax[rng.integers(0, len(ax), size=len(ax))]
        vy = ay[rng.integers(0, len(ay), size=len(ay))]
        boots[b] = _poi(ux, vy)
    ci_low, ci_high = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(point=point, ci_low=float(ci_low), ci_high=float(ci_high), n=len(ax))


@dataclass
class CESResult:
    delta_erased: float
    delta_null_mean: float
    delta_null_std: float
    delta_excess: float
    ces_z: float
    p_exceeds_null: float
    n_null: int


def compute_ces(
    metric_clean: float,
    metric_erased: float,
    metric_null_draws: Sequence[float],
    higher_is_worse: bool = True,
) -> CESResult:
    """Compute Causal Effect Size (CES) of concept erasure vs matched null draws.

    Args:
        metric_clean: baseline metric (e.g. rollout MSE, or closed-loop return).
        metric_erased: metric after LEACE/SPLICE erasure.
        metric_null_draws: sequence of metrics from K matched-null draws (e.g. K=50).
        higher_is_worse: True for loss/MSE/flip-rate (degradation = erased - clean);
                         False for reward/success-rate (degradation = clean - erased).
    """
    nulls = np.asarray(metric_null_draws, dtype=np.float64).ravel()
    if higher_is_worse:
        d_er = float(metric_erased - metric_clean)
        d_null = nulls - metric_clean
    else:
        d_er = float(metric_clean - metric_erased)
        d_null = metric_clean - nulls

    null_mean = float(np.mean(d_null))
    null_std = float(np.std(d_null, ddof=1)) if len(d_null) > 1 else 0.0
    excess = d_er - null_mean
    ces_z = float(excess / max(null_std, 1e-12))
    p_exceeds = float(np.mean(d_er > d_null) + 0.5 * np.mean(d_er == d_null))
    return CESResult(
        delta_erased=d_er,
        delta_null_mean=null_mean,
        delta_null_std=null_std,
        delta_excess=excess,
        ces_z=ces_z,
        p_exceeds_null=p_exceeds,
        n_null=len(d_null),
    )


def classify_quadrant(
    selectivity: float,
    ces_z: float,
    p_exceeds_null: float,
    selectivity_thresh: float = 0.25,
    ces_thresh: float = 2.0,
    p_thresh: float = 0.90,
) -> str:
    """Classify a physical variable into the 4-quadrant Decodability x Causal Necessity taxonomy.

    - Q1_load_bearing_linear: high selectivity AND causally load-bearing (CES > thresh & P > 0.90)
    - Q2_epiphenomenal_decodable: high selectivity AND NOT load-bearing (Decodable != Load-Bearing)
    - Q3_nonlinear_or_distributed: low linear selectivity AND causally load-bearing
    - Q4_absent_inert: low selectivity AND low causal effect
    """
    decodable = selectivity >= selectivity_thresh
    load_bearing = (ces_z >= ces_thresh) and (p_exceeds_null >= p_thresh)
    if decodable and load_bearing:
        return "Q1_load_bearing_linear"
    if decodable and not load_bearing:
        return "Q2_epiphenomenal_decodable"
    if not decodable and load_bearing:
        return "Q3_nonlinear_or_distributed"
    return "Q4_absent_inert"
