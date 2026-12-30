"""Tests for tensoreeg.fidelity (six-metric audit + standalone metrics)."""

from __future__ import annotations

import numpy as np
import pytest

import tensoreeg as te


def test_audit_returns_all_keys(synthetic_anchors):
    anchors, labels = synthetic_anchors
    aug = te.augment_g0(anchors, n_aug=3, sigma=0.15, labels=labels, seed=1)
    res = te.audit_covariance_fidelity(anchors, aug["cov"], aug["anchor"])
    expected = {
        "n_synthetic", "log_euclidean_to_reference",
        "affine_invariant_to_reference", "eigenvalue_correlation",
        "trace_ratio", "condition_number_ratio",
        "anchor_perturbation_distance", "normalized",
    }
    assert set(res.keys()) >= expected
    norm_expected = {
        "log_euclidean", "affine_invariant",
        "anchor_perturbation", "feature_dim",
    }
    assert set(res["normalized"].keys()) == norm_expected


def test_audit_n_synthetic_matches_input(synthetic_anchors):
    anchors, labels = synthetic_anchors
    aug = te.augment_g2(anchors, labels, n_aug=5, seed=2)
    res = te.audit_covariance_fidelity(anchors, aug["cov"], aug["anchor"])
    assert res["n_synthetic"] == aug["cov"].shape[0]


def test_audit_finite_values(synthetic_anchors):
    anchors, labels = synthetic_anchors
    aug = te.augment_g0(anchors, n_aug=3, sigma=0.15, labels=labels, seed=3)
    res = te.audit_covariance_fidelity(anchors, aug["cov"], aug["anchor"])
    for k in ("log_euclidean_to_reference", "affine_invariant_to_reference",
              "anchor_perturbation_distance"):
        assert np.isfinite(res[k]), k


def test_dimension_normalization_factor(synthetic_anchors):
    anchors, labels = synthetic_anchors
    aug = te.augment_g0(anchors, n_aug=3, sigma=0.15, labels=labels, seed=4)
    res = te.audit_covariance_fidelity(anchors, aug["cov"], aug["anchor"])
    p = anchors.shape[1]
    feature_dim = p * (p + 1) / 2
    d_norm = np.sqrt(feature_dim)
    assert res["normalized"]["feature_dim"] == feature_dim
    assert abs(
        res["normalized"]["log_euclidean"]
        - res["log_euclidean_to_reference"] / d_norm
    ) < 1e-12


# -------------------------------------------------------------------------
# Compare the four methods on the seeded synthetic fixture.


def test_fidelity_ranking_e0_g0_g1_g2(synthetic_anchors):
    anchors, labels = synthetic_anchors
    aug_e0 = te.augment_e0(anchors, n_aug=8, g0_sigma=0.15, labels=labels, seed=11)
    aug_g0 = te.augment_g0(anchors, n_aug=8, sigma=0.15, labels=labels, seed=12)
    aug_g1 = te.augment_g1(anchors, labels, n_aug=8, sigma=0.15, seed=13)
    aug_g2 = te.augment_g2(anchors, labels, n_aug=8, beta_alpha=1.0, seed=14)

    le = lambda a: te.audit_covariance_fidelity(
        anchors, a["cov"], a["anchor"]
    )["log_euclidean_to_reference"]
    d_e0, d_g0, d_g1, d_g2 = le(aug_e0), le(aug_g0), le(aug_g1), le(aug_g2)
    # On these anchors G2 has the smallest log-Euclidean distance.
    assert d_g2 == min(d_e0, d_g0, d_g1, d_g2), (
        f"G2 should be the smallest LE distance: "
        f"E0={d_e0:.4f} G0={d_g0:.4f} G1={d_g1:.4f} G2={d_g2:.4f}"
    )


# -------------------------------------------------------------------------
# Individual metric properties.


def test_le_distance_zero_for_self_pair():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 6))
    C = A @ A.T + np.eye(6)
    assert te.cov_logeuclidean_distance(C, C) < 1e-12


def test_eigenvalue_correlation_one_for_self():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((6, 6))
    C = A @ A.T + np.eye(6)
    val = te.cov_eigenvalue_correlation(C, C)
    assert abs(val - 1.0) < 1e-10


def test_trace_ratio_one_for_self():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((6, 6))
    C = A @ A.T + np.eye(6)
    assert abs(te.cov_trace_ratio(C, C) - 1.0) < 1e-12


def test_condition_ratio_one_for_self():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((6, 6))
    C = A @ A.T + np.eye(6)
    assert abs(te.cov_condition_ratio(C, C) - 1.0) < 1e-10


def test_anchor_perturbation_distance_zero_for_identity_synthetic(synthetic_anchors):
    """If the synthetic stack is exactly the anchors, perturbation distance is 0."""
    anchors, _ = synthetic_anchors
    n = anchors.shape[0]
    res = te.cov_anchor_perturbation_distance(anchors, anchors, np.arange(n))
    assert res < 1e-10


def test_audit_handles_empty_synthetic(synthetic_anchors):
    anchors, _ = synthetic_anchors
    p = anchors.shape[1]
    empty = np.empty((0, p, p))
    res = te.audit_covariance_fidelity(anchors, empty, np.empty(0, dtype=int))
    assert res["n_synthetic"] == 0
    assert np.isnan(res["log_euclidean_to_reference"])


@pytest.mark.parametrize("scale", [1e-18, 1e-13, 1e12])
def test_change_of_covariance_units_preserves_audit(scale):
    A = np.array([[2.0, 0.3], [0.3, 1.0]])
    B = np.array([[1.0, -0.4], [-0.4, 3.0]])
    C = scale * np.diag([1.0, 2.0])
    distance = te.cov_affine_invariant_distance
    assert distance(C, C) == pytest.approx(0, abs=1e-12)
    assert distance(C, 10 * C) == pytest.approx(np.sqrt(2) * np.log(10))
    assert distance(10 * C, C) == pytest.approx(np.sqrt(2) * np.log(10))
    assert te.cov_trace_ratio(C, C) == pytest.approx(1)
    assert te.cov_condition_ratio(scale * np.diag([1.0, 8.0]), C) == pytest.approx(4)
    base = te.audit_covariance_fidelity([A], [B], [0])
    scaled = te.audit_covariance_fidelity([scale * A], [scale * B], [0])
    for key, value in base.items():
        assert scaled[key] == pytest.approx(value, rel=1e-10)


def test_relative_floor_treats_both_spectra_symmetrically():
    a = np.diag([1e-15, 1.0])
    b = np.diag([1.0, 2.0])
    d = te.cov_affine_invariant_distance
    assert d(a, b, 1e-8) == pytest.approx(d(b, a, 1e-8), rel=1e-10)
    assert d(a, a, 1e-8) == pytest.approx(0, abs=1e-12)
    rotated = np.array([[1, 1 - 1e-13], [1 - 1e-13, 1]])
    assert d(rotated, rotated) == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="eigenvalue_floor"):
        d(a, b, -1)
    with pytest.raises(ValueError, match="trace"):
        te.cov_trace_ratio(b, np.zeros_like(b))
    assert np.isnan(te.cov_eigenvalue_correlation([[1]], [[1]]))


def test_explicit_reference_and_anchor_indices():
    a = np.diag([1.0, 2.0])
    anchors = [a, 3 * a]
    assert te.audit_covariance_fidelity(anchors, [a], [0])["trace_ratio"] == 0.5
    assert te.audit_covariance_fidelity(anchors, [a], [0], a)["trace_ratio"] == 1
    for bad in (-1, 0.5, 2, np.nan):
        with pytest.raises(ValueError, match="anchor_idx"):
            te.cov_anchor_perturbation_distance(anchors, [a], [bad])
