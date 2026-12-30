"""Check the calibration and alignment actually delivered to the caller."""

import numpy as np
import pytest

import tensoreeg as te
from tensoreeg.augmentation import g1


def _median_anchor_distance(x, result):
    return np.median([
        te.cov_logeuclidean_distance(x[i], matrix)
        for i, matrix in zip(result["anchor"], result["cov"])
    ])


def _identity_residual(covs):
    vals, vecs = np.linalg.eigh(covs)
    logs = (vecs * np.log(vals[:, None, :])) @ vecs.transpose(0, 2, 1)
    return np.linalg.norm(logs.mean(axis=0))


def test_e0_matches_realised_g0_with_fixed_draws(example_anchors):
    for seed in range(1, 31):
        e0 = te.augment_e0(example_anchors, 3, 0.15, seed=seed)
        g0 = te.augment_g0(example_anchors, 3, 0.15, seed=seed)
        actual = _median_anchor_distance(example_anchors, e0)
        target = _median_anchor_distance(example_anchors, g0)
        assert e0["diagnostic"]["rho"] == pytest.approx(actual / target, rel=1e-9)
        assert e0["diagnostic"]["success"] and abs(actual / target - 1) <= 0.10


def test_e0_scale_and_unreachable_target():
    x = np.array([np.diag([1, 2]), np.diag([3, 1])])
    baseline = te.augment_e0(x, seed=6)
    for scale in (1e-13, 1e8):
        scaled = te.augment_e0(x * scale, seed=6)
        assert scaled["params"]["sigma_e"] / scale == pytest.approx(
            baseline["params"]["sigma_e"]
        )
        np.testing.assert_allclose(scaled["cov"] / scale, baseline["cov"])
    with pytest.warns(RuntimeWarning, match="E0 missed"):
        bad = te.augment_e0(x, seed=6, eigenvalue_floor=100)
    assert not bad["diagnostic"]["success"]
    with pytest.raises(ValueError, match="tolerance_relative"):
        te.augment_e0(x, tolerance_relative=-0.1)


def test_default_64_channel_calibration_and_alignment():
    sim = te.sim_eeg_master(seed=42, verbose=False)
    x = te.tensor_to_cov(sim["data"])
    e0 = te.augment_e0(x, 3, 0.15, seed=1001)
    assert e0["diagnostic"]["success"]
    assert e0["diagnostic"]["achieved_distance_e0"] == pytest.approx(
        _median_anchor_distance(x, e0)
    )

    aligned = te.augment_a0(x, [np.eye(64)])
    diag = aligned["diagnostic"]
    residual = _identity_residual(aligned["cov"])
    assert diag["source"]["converged"] and diag["target"]["converged"]
    assert diag["target"]["iterations"] == 0
    assert residual < 1e-6
    assert abs(residual - diag["source"]["residual"]) < 1e-8


def test_a0_tiny_scale_and_iteration_limit(example_anchors):
    x = example_anchors * 1e-13
    target = x * 4
    aligned = te.augment_a0(x, target)
    np.testing.assert_allclose(aligned["cov"] / 1e-13, target / 1e-13, atol=1e-9)
    with pytest.warns(RuntimeWarning, match="source mean did not converge"):
        bad = te.augment_a0(x, [np.eye(6)], max_iter=1)
    diag = bad["diagnostic"]["source"]
    assert not diag["converged"]
    assert diag["iterations"] == 1
    assert diag["residual"] == pytest.approx(_identity_residual(bad["cov"]), rel=1e-8)
    with pytest.raises(ValueError, match="tol"):
        te.augment_a0(x, target, tol=0)
    with pytest.raises(ValueError, match="max_iter"):
        te.augment_a0(x, target, max_iter=0)


def test_g1_one_factor_per_class_single_channel(monkeypatch):
    x = np.arange(1, 7).reshape(6, 1, 1)
    labels = np.array(["A", "B"] * 3)
    baseline = te.augment_g1(x, labels, n_aug=2, seed=2)
    chol = g1.cholesky
    calls = []

    def counter(matrix, **kwargs):
        calls.append(matrix.shape)
        return chol(matrix, **kwargs)

    monkeypatch.setattr(g1, "cholesky", counter)
    result = te.augment_g1(x, labels, n_aug=2, seed=2)
    assert calls == [(1, 1), (1, 1)]
    assert np.all(result["cov"] > 0)
    np.testing.assert_array_equal(result["labels"], labels[result["anchor"]])
    np.testing.assert_array_equal(result["cov"], baseline["cov"])
