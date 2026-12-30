"""Tests for the SimEEG simulation engine."""

from __future__ import annotations

import numpy as np
import pytest

import tensoreeg as te


# -------------------------------------------------------------------------
# Geometry / mixing


def test_generate_geometry_mixing_shapes():
    geo = te.generate_geometry_mixing(n_channels=16, n_sources=5)
    assert geo["coords_sens"].shape == (16, 3)
    assert geo["coords_src"].shape == (5, 3)
    assert geo["A_base"].shape == (16, 5)
    assert geo["L_sym"].shape == (16, 16)


def test_geometry_columns_unit_norm():
    geo = te.generate_geometry_mixing(n_channels=20, n_sources=4)
    norms = np.linalg.norm(geo["A_base"], axis=0)
    assert np.allclose(norms, 1.0, atol=1e-10)


def test_sources_inside_brain_volume():
    geo = te.generate_geometry_mixing(n_channels=10, n_sources=8)
    radii = np.linalg.norm(geo["coords_src"], axis=1)
    assert np.all(radii < 0.8 + 1e-9)


def test_sensors_on_upper_hemisphere():
    geo = te.generate_geometry_mixing(n_channels=32, n_sources=4)
    z = geo["coords_sens"][:, 2]
    assert np.all(z >= 0 - 1e-9)
    assert np.all(z <= 1 + 1e-9)


# -------------------------------------------------------------------------
# Drift rotations


def test_drift_rotations_orthogonal_ou():
    rots = te.generate_drift_rotations(
        n_sources=5, n_trials=10, alpha_ou=0.95,
        sigma_eps=0.05, process="ou",
        rng=np.random.default_rng(0),
    )
    assert len(rots) == 10
    for R in rots:
        # Orthogonal: R @ R.T == I.
        err = np.linalg.norm(R @ R.T - np.eye(5))
        assert err < 1e-8


def test_drift_rotations_orthogonal_fbm():
    rots = te.generate_drift_rotations(
        n_sources=4, n_trials=8, hurst=0.85,
        sigma_eps=0.05, process="fbm",
        rng=np.random.default_rng(0),
    )
    for R in rots:
        err = np.linalg.norm(R @ R.T - np.eye(4))
        assert err < 1e-8


def test_drift_rotations_n_sources_one_returns_identity():
    rots = te.generate_drift_rotations(n_sources=1, n_trials=4)
    for R in rots:
        assert R.shape == (1, 1)
        assert R[0, 0] == 1.0


# -------------------------------------------------------------------------
# VAR(2) sources


def test_var2_system_stable():
    rng = np.random.default_rng(0)
    sys = te.setup_var2_system(n_sources=5, fs=250.0,
                                target_freqs=[10, 12, 8, 14, 11], rng=rng)
    assert sys["Phi1"].shape == (5, 5)
    assert sys["Phi2"].shape == (5, 5)
    # Spectral radius of companion matrix < 1.
    top = np.hstack([sys["Phi1"], sys["Phi2"]])
    bot = np.hstack([np.eye(5), np.zeros((5, 5))])
    comp = np.vstack([top, bot])
    rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
    assert rho < 1.0, f"VAR(2) is unstable, spectral radius {rho}"


def test_sim_source_var2_runs():
    rng = np.random.default_rng(0)
    sys = te.setup_var2_system(5, 250.0, [10, 12, 8, 14, 11], rng=rng)
    S = te.sim_source_var2(200, 5, sys, rng=rng)
    assert S.shape == (200, 5)
    assert np.all(np.isfinite(S))
    # Mean-centred.
    assert np.allclose(S.mean(axis=0), 0.0, atol=1e-10)


def test_sim_source_task_default_active():
    S = te.sim_source_task(n_time=200, n_sources=5, fs=250.0)
    assert S.shape == (200, 5)
    # Default active_idx = [0, 1, 2] -> first three columns active, others zero.
    assert np.allclose(S[:, 3], 0.0)
    assert np.allclose(S[:, 4], 0.0)
    assert not np.allclose(S[:, 0], 0.0)


# -------------------------------------------------------------------------
# Master engine


def test_sim_eeg_master_smoke():
    sim = te.sim_eeg_master(
        n_trials=4, n_time=200, n_channels=8, n_sources=4, fs=250.0,
        target_freqs=[10, 12, 11, 9], seed=42, verbose=False,
    )
    assert sim["data"].shape == (200, 8, 4)
    assert sim["labels"].shape == (4,)
    assert len(sim["audit"]) == 4
    assert sim["geometry"]["A_base"].shape == (8, 4)


def test_sim_eeg_master_reproducible():
    s1 = te.sim_eeg_master(
        n_trials=2, n_time=100, n_channels=4, n_sources=2, fs=250.0,
        target_freqs=[10, 12], seed=7, verbose=False,
    )
    s2 = te.sim_eeg_master(
        n_trials=2, n_time=100, n_channels=4, n_sources=2, fs=250.0,
        target_freqs=[10, 12], seed=7, verbose=False,
    )
    assert np.allclose(s1["data"], s2["data"])


def test_sim_eeg_master_realised_snr_close_to_target():
    """Class 0 uses the requested SNR, class 1 applies the two gains."""
    sim = te.sim_eeg_master(
        n_trials=4, n_time=400, n_channels=8, n_sources=4, fs=250.0,
        snr_neural_db=5.0,
        target_freqs=[10, 12, 11, 9], seed=42, verbose=False,
    )
    snrs = np.array([row["Realized_SNR_Neural"] for row in sim["audit"]])
    expected = 5.0 + sim["labels"] * 20 * np.log10(1.5 / 0.8)
    np.testing.assert_allclose(snrs, expected, rtol=1e-12)


def test_sim_eeg_master_alternating_labels():
    sim = te.sim_eeg_master(
        n_trials=6, n_time=100, n_channels=4, n_sources=2, fs=250.0,
        target_freqs=[10, 12], seed=1, verbose=False,
    )
    assert list(sim["labels"]) == [0, 1, 0, 1, 0, 1]


# -------------------------------------------------------------------------
# Multi-run wrapper


def test_sim_multirun_session():
    multi = te.sim_multirun_session(
        n_runs=3, trials_per_run=3, gap_trials=2,
        n_time=100, n_channels=4, n_sources=2,
        target_freqs=[10, 12], seed=11, verbose=False,
    )
    assert len(multi["x"]) == 9
    assert list(multi["run"]) == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert multi["fs"] == 250.0
    assert len(multi["ch_names"]) == 4


# -------------------------------------------------------------------------
# tensor_to_cov utility


def test_tensor_to_cov_spd_output():
    sim = te.sim_eeg_master(
        n_trials=4, n_time=200, n_channels=6, n_sources=3, fs=250.0,
        target_freqs=[10, 12, 11], seed=0, verbose=False,
    )
    cov = te.tensor_to_cov(sim["data"], ridge=1e-6, centre=True)
    assert cov.shape == (4, 6, 6)
    for k in range(cov.shape[0]):
        e = np.linalg.eigvalsh(cov[k])
        assert np.all(e > 0), f"trial {k} not SPD"


def test_class_gains_preserve_artifacts_and_change_covariance_shape():
    def simulate(cls):
        return te.sim_eeg_master(
            4, 400, 8, 4, class_labels=[cls] * 4, seed=42, verbose=False
        )

    x, y = simulate(0), simulate(1)
    assert any(a["Fast_Artifact_Power"] > 0 for a in x["audit"])
    for a, b in zip(x["audit"], y["audit"]):
        assert b["Task_Power"] == pytest.approx(1.5**2 * a["Task_Power"])
        assert b["Background_Power"] == pytest.approx(0.8**2 * a["Background_Power"])
        assert a["Drift_Power"] == pytest.approx(0.5 * a["Neural_Power"])
        assert a["Drift_Power"] == b["Drift_Power"]
        assert a["Fast_Artifact_Power"] == b["Fast_Artifact_Power"]
        if a["Fast_Artifact_Power"] > 0:
            assert a["Fast_Artifact_Power"] == pytest.approx(a["Neural_Power"])
        else:
            assert np.isnan(a["Realized_SNR_Artifact"])

    def shape(z):
        cov = np.cov(z["data"][:, :, 0], rowvar=False)
        return cov / np.trace(cov)

    assert np.linalg.norm(shape(x) - shape(y)) > 1e-3


def test_ac_power_removes_offsets_and_handles_short_records():
    t = np.arange(500) / 250
    wave = np.column_stack([np.sin(2 * np.pi * 10 * t), np.cos(2 * np.pi * 10 * t)])
    power = te.calc_ac_power(wave, 250)
    assert power == pytest.approx(0.5, abs=1e-5)
    assert te.calc_ac_power(wave + [10, -50], 250) == pytest.approx(power, abs=1e-12)
    assert te.calc_ac_power(np.full((1, 3), 7), 250) == 0.0
    assert te.calc_ac_power(np.full((8, 2), 7), 250) == 0.0
    assert te.calc_ac_power(np.array([[1], [3]]), 250) == pytest.approx(1.0)
    # One cosine bin exactly at 0.1 Hz has half amplitude after two passes.
    cutoff = np.cos(np.pi * (np.arange(10) + 0.5) / 10)[:, None]
    assert te.calc_ac_power(cutoff, 2) == pytest.approx(0.125, abs=1e-12)
    with pytest.raises(ValueError, match="0.2 Hz"):
        te.calc_ac_power(wave, 0.2)


@pytest.mark.parametrize("h", [0.25, 0.5, 0.85])
def test_fbm_increment_covariance(h):
    from tensoreeg.simulation.manifold import _angle_path_fbm

    rng = np.random.default_rng(42)
    paths = np.stack([_angle_path_fbm(9, h, 0.05, rng) for _ in range(400)])
    assert np.all(paths[:, 0] == 0)
    increments = np.diff(paths, axis=1) / 0.05
    assert np.mean(increments**2) == pytest.approx(1, abs=0.1)
    lag1 = np.mean(increments[:, :-1] * increments[:, 1:])
    assert lag1 == pytest.approx(2 ** (2 * h - 1) - 1, abs=0.1)
    rots = te.generate_drift_rotations(2, 6, process="fbm", hurst=h, rng=rng)
    np.testing.assert_allclose(rots[0], np.eye(2))
    assert np.linalg.norm(rots[1] - np.eye(2)) > 0
    np.testing.assert_allclose(rots[1].T @ rots[1], np.eye(2), atol=1e-12)
    np.testing.assert_array_equal(_angle_path_fbm(1, h, 0.05, rng), [0.0])
    np.testing.assert_array_equal(_angle_path_fbm(4, h, 0, rng), np.zeros(4))


@pytest.mark.parametrize("freq", [10, 25])
def test_single_source_var_preserves_pole_frequency(freq):
    system = te.setup_var2_system(1, 128, [freq])
    np.testing.assert_allclose(system["Phi1"], [[1.9 * np.cos(2 * np.pi * freq / 128)]])
    np.testing.assert_allclose(system["Phi2"], [[-0.95**2]])


@pytest.mark.parametrize("fs", [32, 40])
def test_emg_cutoff_checked_before_random_draws(fs):
    rng = np.random.default_rng(19)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="40 Hz"):
        te.sim_artifacts(128, 8, fs, np.zeros((8, 3)), rng=rng)
    assert rng.bit_generator.state == state
    for seed in (1, 3):
        with pytest.raises(ValueError, match="40 Hz"):
            te.sim_eeg_master(1, 128, 8, 3, fs, seed=seed, verbose=False)


def test_single_channel_runs_keep_trial_matrices_and_discard_the_gap():
    session = te.sim_multirun_session(
        2, 2, 1, False, n_time=64, n_channels=1, n_sources=1, fs=128, seed=12
    )
    full = te.sim_eeg_master(5, 64, 1, 1, 128, seed=12, verbose=False)
    kept = [0, 1, 3, 4]
    np.testing.assert_array_equal(session["y"], full["labels"][kept])
    np.testing.assert_array_equal(session["x"], np.moveaxis(full["data"][:, :, kept], -1, 0))
