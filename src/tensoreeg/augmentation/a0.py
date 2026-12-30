"""A0: transductive Riemannian alignment toward an unlabeled target manifold."""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
from scipy.linalg import eigh

from .. import spd
from ._common import CovStack, coerce_cov_stack, coerce_labels

__all__ = ["augment_cov_alignment_riemannian"]


def _riemann_mean(cov_stack: np.ndarray, max_iter: int, tol: float, side: str):
    """Return the roots and residual of the same affine-invariant mean iterate."""
    def evaluate(mean):
        vals, vecs = eigh(0.5 * (mean + mean.T))
        if np.any(vals <= 0):
            raise ValueError("The covariance mean must be positive definite.")
        root = np.sqrt(vals)
        sqrt_m = (vecs * root) @ vecs.T
        inv_sqrt = (vecs / root) @ vecs.T
        tangent = np.zeros_like(mean)
        for matrix in cov_stack:
            tangent += spd.spd_logm(inv_sqrt @ matrix @ inv_sqrt)
        tangent /= len(cov_stack)
        return sqrt_m, inv_sqrt, tangent, float(np.linalg.norm(tangent))

    sqrt_m, inv_sqrt, tangent, residual = evaluate(cov_stack.mean(axis=0))
    iterations = 0
    step = 1.0
    while iterations < max_iter and residual > tol:
        # Shorten a step if it loses positive definiteness or fails to
        # decrease the residual sufficiently. Reuse accepted step sizes.
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                update = sqrt_m @ spd.spd_expm(step * tangent) @ sqrt_m
                candidate = evaluate(update)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            candidate = None
        if (candidate is None or not np.isfinite(candidate[3])
                or candidate[3] > max(tol, residual * (1 - 0.2 * step))):
            step /= 2
            if step < 2**-20:
                break
            continue
        sqrt_m, inv_sqrt, tangent, residual = candidate
        iterations += 1

    converged = bool(residual <= tol)
    if not converged:
        warnings.warn(
            f"A0 {side} mean did not converge after {iterations} updates "
            f"(residual {residual:.6g}, tol {tol:.6g}).",
            RuntimeWarning, stacklevel=3,
        )
    return sqrt_m, inv_sqrt, {
        "iterations": iterations, "residual": residual, "converged": converged,
    }


def augment_cov_alignment_riemannian(
    source_cov_list: CovStack,
    target_cov_list: CovStack,
    labels: Optional[Sequence] = None,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict:
    r"""Riemannian alignment of source covariances toward a target manifold (A0).

    Whitens the source-session anchor covariances toward the affine-
    invariant Riemannian mean of an **unlabeled** target-session
    covariance stack:

    .. math::

        W = M_T^{1/2} M_S^{-1/2},
        \\qquad
        \\tilde C_i = W C_i W^{\\top}.

    A0 uses unlabeled target covariances. Shen (2026) therefore reports
    it separately in the supplement and excludes it from the
    non-inferiority tests (https://doi.org/10.3390/sym18121952).

    Parameters
    ----------
    source_cov_list : list of (p, p) ndarray, or (n_src, p, p) ndarray
        SPD source-session anchor covariances.
    target_cov_list : list of (p, p) ndarray, or (n_tgt, p, p) ndarray
        SPD target-session covariances (unlabeled). Only their geometry
        is used.
    labels : sequence, optional
        Anchor labels passed through to the result for downstream code.
    max_iter : int, default 100
        Maximum number of accepted updates per mean.
    tol : float, default 1e-6
        Convergence threshold for the Frobenius norm of the mean log
        matrix after whitening by the current mean.

    Returns
    -------
    dict
        Aligned ``cov``, ``labels``, ``params`` and ``diagnostic``. The ``source``
        and ``target`` diagnostics each give ``iterations`` (accepted updates),
        the final ``residual`` and a ``converged`` flag. If a mean misses the
        tolerance, the function warns and uses the last accepted estimate.
    """
    source = coerce_cov_stack(source_cov_list, "source_cov_list")
    target = coerce_cov_stack(target_cov_list, "target_cov_list")
    n_src, p, _ = source.shape
    if target.shape[1] != p:
        raise ValueError(
            "source and target covariances must have the same dimension."
        )
    labels_arr = coerce_labels(labels, n_src)

    if not n_src or not len(target) or not p:
        raise ValueError("Both stacks must contain non-empty SPD matrices.")
    if not (np.isscalar(max_iter) and float(max_iter).is_integer() and max_iter >= 1):
        raise ValueError("max_iter must be a positive integer.")
    if not (np.isscalar(tol) and np.isfinite(tol) and tol > 0):
        raise ValueError("tol must be a positive finite number.")

    _, src_inv_sqrt, source_info = _riemann_mean(source, max_iter, tol, "source")
    tgt_sqrt, _, target_info = _riemann_mean(target, max_iter, tol, "target")
    W = tgt_sqrt @ src_inv_sqrt

    aligned = np.empty_like(source)
    for i in range(n_src):
        A = W @ source[i] @ W.T
        aligned[i] = 0.5 * (A + A.T)

    return {
        "cov": aligned,
        "labels": labels_arr,
        "params": {"uses_target": "unlabeled_covariance_only",
                   "max_iter": int(max_iter), "tol": float(tol)},
        "diagnostic": {"source": source_info, "target": target_info},
    }
