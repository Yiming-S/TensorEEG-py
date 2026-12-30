"""Tests for tensoreeg.manifest (read CSV + replay)."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

import tensoreeg as te


def test_read_calibration_manifest_basic(example_manifest_path):
    rows = te.read_calibration_manifest(example_manifest_path)
    assert len(rows) == 10  # 5 methods x 2 classes
    methods = {r["method_code"] for r in rows}
    assert methods == {"R0", "E0", "G0", "G1", "G2"}
    classes = {r["class_label"] for r in rows}
    assert classes == {0, 1}
    # real_trial_ids parses to a Python list of ints.
    for r in rows:
        assert isinstance(r["real_trial_ids"], list)
        for tid in r["real_trial_ids"]:
            assert isinstance(tid, int)


def test_read_calibration_manifest_missing_file():
    with pytest.raises(FileNotFoundError):
        te.read_calibration_manifest("/nonexistent/path.csv")


def test_read_calibration_manifest_missing_columns():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bad.csv")
        with open(path, "w") as fh:
            fh.write("dataset,subject\nfoo,1\n")
        with pytest.raises(ValueError, match="missing required columns"):
            te.read_calibration_manifest(path)


def test_replay_g2_byte_equivalent_to_direct(
    example_manifest_path, example_anchors, example_labels
):
    """Replay and a direct seeded G2 call must agree exactly within Python."""
    manifest = te.read_calibration_manifest(example_manifest_path)
    g2_group = [r for r in manifest if r["method_code"] == "G2"]
    g2_seed = g2_group[0]["method_seed"]

    replayed = te.replay_from_manifest(
        g2_group, example_anchors, example_labels,
        ratio_per_anchor=3, g2_beta_alpha=1.0,
    )
    direct = te.augment_g2(
        example_anchors, example_labels,
        n_aug=3, beta_alpha=1.0, seed=g2_seed,
    )
    assert replayed["cov"].shape == direct["cov"].shape
    max_diff = float(np.max(np.abs(replayed["cov"] - direct["cov"])))
    assert max_diff == 0.0


def test_replay_r0_returns_empty_stack(
    example_manifest_path, example_anchors, example_labels
):
    manifest = te.read_calibration_manifest(example_manifest_path)
    r0_group = [r for r in manifest if r["method_code"] == "R0"]
    res = te.replay_from_manifest(r0_group, example_anchors, example_labels)
    assert res["cov"].shape == (0, example_anchors.shape[1], example_anchors.shape[1])


def test_replay_a0_raises(
    example_manifest_path, example_anchors, example_labels
):
    """A0 is not replayable from manifest seeds."""
    manifest = te.read_calibration_manifest(example_manifest_path)
    # The bundled manifest has no A0 row, but we synthesise one to test.
    fake = dict(manifest[0])
    fake["method_code"] = "A0"
    with pytest.raises(NotImplementedError, match="transductive"):
        te.replay_from_manifest([fake], example_anchors, example_labels)


def test_replay_validates_manifest_group_uniqueness(
    example_manifest_path, example_anchors, example_labels
):
    manifest = te.read_calibration_manifest(example_manifest_path)
    g0_rows = [r for r in manifest if r["method_code"] == "G0"]
    g1_rows = [r for r in manifest if r["method_code"] == "G1"]
    mixed = g0_rows + g1_rows
    with pytest.raises(ValueError, match="exactly one"):
        te.replay_from_manifest(mixed, example_anchors, example_labels)


def test_replay_unknown_method_raises(
    example_manifest_path, example_anchors, example_labels
):
    manifest = te.read_calibration_manifest(example_manifest_path)
    fake = dict(manifest[0])
    fake["method_code"] = "ZZ"
    with pytest.raises(ValueError, match="unknown method_code"):
        te.replay_from_manifest([fake], example_anchors, example_labels)


def test_replay_each_method_has_correct_count(
    example_manifest_path, example_anchors, example_labels
):
    manifest = te.read_calibration_manifest(example_manifest_path)
    n = example_anchors.shape[0]
    for method in ("E0", "G0", "G1", "G2"):
        group = [r for r in manifest if r["method_code"] == method]
        res = te.replay_from_manifest(
            group, example_anchors, example_labels, ratio_per_anchor=3
        )
        assert res["cov"].shape == (n * 3, example_anchors.shape[1], example_anchors.shape[2]), method


@pytest.fixture
def g2_rows(example_manifest_path):
    return [row for row in te.read_calibration_manifest(example_manifest_path)
            if row["method_code"] == "G2"]


def test_manifest_ratio_and_explicit_override(g2_rows, example_anchors, example_labels):
    x, y = example_anchors, example_labels
    group = [dict(row, n_synthetic_per_anchor=1) for row in reversed(g2_rows)]
    replay = te.replay_from_manifest(group, x, y)
    direct = te.augment_g2(x, y, n_aug=1, seed=group[0]["method_seed"])
    np.testing.assert_array_equal(replay["cov"], direct["cov"])
    override = te.replay_from_manifest(group, x, y, ratio_per_anchor=2)
    assert len(override["cov"]) == 2 * len(x)
    with pytest.raises(ValueError, match="ratio_per_anchor"):
        te.replay_from_manifest(group, x, y, ratio_per_anchor=1.5)
    group[1]["n_synthetic_per_anchor"] = 2
    with pytest.raises(ValueError, match="n_synthetic_per_anchor"):
        te.replay_from_manifest(group, x, y, ratio_per_anchor=2)
    for row in group:
        row["n_synthetic_per_anchor"] = 0
    with pytest.raises(ValueError, match="n_synthetic_per_anchor"):
        te.replay_from_manifest(group, x, y)
    for row in group:
        row["method_code"] = "R0"
    assert len(te.replay_from_manifest(group, x, y, ratio_per_anchor=2)["cov"]) == 0
    for row in group:
        row["n_synthetic_per_anchor"] = 1
    with pytest.raises(ValueError, match="n_synthetic_per_anchor"):
        te.replay_from_manifest(group, x, y)


def test_replay_checks_source_labels(g2_rows, example_anchors, example_labels):
    with pytest.raises(ValueError, match="source_labels"):
        te.replay_from_manifest(g2_rows, example_anchors, example_labels[::-1])


@pytest.mark.parametrize("key,value,error", [
    ("method_seed", 42, "method_seed"),
    ("real_seed", 52, "real_seed"),
    ("method_seed", 1.5, "method_seed"),
    ("method_seed", None, "method_seed"),
    ("status", "failed_match", "status"),
    ("resample_id", 2, "exactly one"),
    ("class_label", 0, "one row per class"),
    ("n_real_trials", 5, "n_real_trials"),
    ("n_synthetic_per_anchor", 1.2, "n_synthetic_per_anchor"),
    ("real_trial_ids", [4, 5, 6], "real_trial_ids"),
    ("real_trial_ids", [4, 5, 6, 6], "distinct"),
    ("real_trial_ids", [4, 5, 6, 8], "outside source range"),
    ("real_trial_ids", [4, 5, 6, -1], "outside source range"),
    ("real_trial_ids", [4, 5, 6, 7.1], "real_trial_ids"),
])
def test_replay_checks_each_row(g2_rows, example_anchors, example_labels, key, value, error):
    g2_rows[1][key] = value
    with pytest.raises(ValueError, match=error):
        te.replay_from_manifest(g2_rows, example_anchors, example_labels)


def test_csv_uint64_seed_and_invalid_ids(tmp_path, example_manifest_path,
                                        example_anchors, example_labels):
    from pathlib import Path

    text = Path(example_manifest_path).read_text()
    seed = 2**64 - 1
    path = tmp_path / "manifest.csv"
    path.write_text(text.replace("1004", str(seed)))
    group = [r for r in te.read_calibration_manifest(path) if r["method_code"] == "G2"]
    assert all(r["method_seed"] == seed for r in group)
    replay = te.replay_from_manifest(group, example_anchors, example_labels)
    assert replay["params"]["method_seed"] == seed
    direct = te.augment_g2(example_anchors, example_labels, n_aug=3, seed=seed)
    np.testing.assert_array_equal(replay["cov"], direct["cov"])
    group[1]["method_seed"] = seed - 1
    with pytest.raises(ValueError, match="method_seed"):
        te.replay_from_manifest(group, example_anchors, example_labels)
    for ids in ("[0.5, 1]", "[0, 1,]", "[0, true]", "0, 1"):
        path.write_text(text.replace("[0, 1, 2, 3]", ids))
        with pytest.raises(ValueError, match="real_trial_ids"):
            te.read_calibration_manifest(path)
    path.write_text(text.replace("1004", "1004.5"))
    with pytest.raises(ValueError, match="method_seed"):
        te.read_calibration_manifest(path)
