"""E0: amplitude-matched Euclidean covariance perturbation (off-manifold control)."""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np

from .. import spd
from ._common import CovStack, coerce_cov_stack, coerce_labels, make_rng

__all__ = ["augment_cov_amplitude_matched_euclidean"]


def _anchor_log_distances(
    anchors_log: np.ndarray, augmented: np.ndarray, anchor_idx: np.ndarray
) -> np.ndarray:
    """Per-synthetic log-Euclidean distance back to its anchor."""
    out = np.empty(len(augmented), dtype=float)
    for k, C in enumerate(augmented):
        diff = spd.spd_logm(C) - anchors_log[anchor_idx[k]]
        out[k] = float(np.linalg.norm(diff))
    return out


def augment_cov_amplitude_matched_euclidean(
    cov_list: CovStack,
    n_aug: int = 5,
    g0_sigma: float = 0.10,
    labels: Optional[Sequence] = None,
    seed: Optional[int] = None,
    eigenvalue_floor: Optional[float] = None,
    tolerance_relative: float = 0.10,
) -> dict:
    r"""Amplitude-matched Euclidean covariance perturbation (E0).

    E0 adds symmetric Gaussian perturbations to each anchor and projects
    the result onto the SPD cone. It matches the median log-Euclidean
    distance to the anchors against the G0 perturbations at ``g0_sigma``.

    Each replicate uses the same random draw throughout calibration.
    The search starts at the median minimum anchor eigenvalue times
    ``g0_sigma``, doubles the noise scale to bracket the target and
    bisects the interval. It returns the closest evaluated stack and
    warns if that stack misses ``tolerance_relative``.

    ``eigenvalue_floor`` is an optional positive absolute projection floor.
    The default is one millionth of the median per-anchor mean variance,
    capped at half the smallest anchor eigenvalue. Projection also guards
    against roundoff at the scale of each matrix.

    Returns
    -------
    result : dict
        Same shape as :func:`augment_cov_riemannian` plus a
        ``diagnostic`` dict containing ``rho`` (achieved /
        ``target_distance``) and a ``success`` flag.
    """
    anchors = coerce_cov_stack(cov_list, "cov_list")
    n_anchor, p, _ = anchors.shape
    if not n_anchor or not p:
        raise ValueError("cov_list must contain non-empty SPD matrices.")
    if not (np.isscalar(n_aug) and float(n_aug).is_integer() and n_aug >= 1):
        raise ValueError("n_aug must be a positive integer.")
    n_aug = int(n_aug)
    if not (np.isscalar(g0_sigma) and np.isfinite(g0_sigma) and g0_sigma > 0):
        raise ValueError("g0_sigma must be a single positive finite number.")
    if eigenvalue_floor is not None and not (
        np.isscalar(eigenvalue_floor) and np.isfinite(eigenvalue_floor)
        and eigenvalue_floor > 0
    ):
        raise ValueError("eigenvalue_floor must be a positive finite number.")
    if not (np.isscalar(tolerance_relative) and np.isfinite(tolerance_relative)
            and tolerance_relative >= 0):
        raise ValueError("tolerance_relative must be a non-negative finite number.")
    labels_arr = coerce_labels(labels, n_anchor)
    rng = make_rng(seed)

    total = n_anchor * n_aug
    anchors_log = np.stack([spd.spd_logm(anchors[i]) for i in range(n_anchor)])

    minima = np.linalg.eigvalsh(anchors)[:, 0]
    if eigenvalue_floor is None:
        scales = np.trace(anchors, axis1=1, axis2=2) / p
        eigenvalue_floor = min(1e-6 * np.median(scales), 0.5 * minima.min())

    # Use G0's random draws for the target. E0 uses a second, fixed set.
    anchor_idx = np.repeat(np.arange(n_anchor, dtype=np.int64), n_aug)
    g0 = rng.normal(scale=g0_sigma, size=(total, p, p))
    g0 = 0.5 * (g0 + g0.transpose(0, 2, 1))
    target_distance = float(np.median(np.linalg.norm(g0, axis=(1, 2))))
    if not np.isfinite(target_distance) or target_distance <= 0:
        raise ValueError("g0_sigma produced an invalid target distance.")
    del g0
    noise = rng.standard_normal((total, p, p))
    noise = 0.5 * (noise + noise.transpose(0, 2, 1))

    lower, upper = 0.0, np.inf
    scale = float(g0_sigma * np.median(minima))
    best_error = np.inf
    for step in range(60):
        samples = np.empty_like(noise)
        for k, i in enumerate(anchor_idx):
            samples[k] = spd.spd_project(anchors[i] + scale * noise[k], eigenvalue_floor)
        distances = _anchor_log_distances(anchors_log, samples, anchor_idx)
        achieved = float(np.median(distances))
        error = abs(achieved / target_distance - 1.0)
        if step == 0 or error < best_error:
            best_error = error
            sigma_e, out_cov, achieved_med = scale, samples, achieved
        if best_error <= min(1e-3, tolerance_relative):
            break
        if achieved < target_distance:
            lower = scale
        else:
            upper = scale
        scale = lower + (upper - lower) / 2 if np.isfinite(upper) else 2 * lower
        if not np.isfinite(scale) or scale in (lower, upper):
            break

    rho = achieved_med / target_distance
    if best_error > tolerance_relative:
        warnings.warn(
            f"E0 missed the requested amplitude tolerance (rho = {rho:.6g}).",
            RuntimeWarning, stacklevel=2,
        )
    rep_idx = np.tile(np.arange(n_aug, dtype=np.int64), n_anchor)
    out_labels = None if labels_arr is None else labels_arr[anchor_idx]

    return {
        "cov": out_cov,
        "anchor": anchor_idx,
        "replicate": rep_idx,
        "labels": out_labels,
        "params": {
            "g0_sigma": float(g0_sigma),
            "sigma_e": sigma_e,
            "n_aug": n_aug,
            "seed": seed,
            "eigenvalue_floor": float(eigenvalue_floor),
        },
        "diagnostic": {
            "target_distance_g0": target_distance,
            "achieved_distance_e0": achieved_med,
            "rho": rho,
            "tolerance": float(tolerance_relative),
            "success": bool(best_error <= tolerance_relative),
        },
    }
