"""Master controller: ``sim_eeg_master`` (orchestrates the full pipeline)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .._utils import calc_ac_power
from .physics import generate_geometry_mixing
from .manifold import generate_drift_rotations
from .sources import setup_var2_system, sim_source_var2, sim_source_task
from .artifacts import sim_artifacts, _check_artifact_fs

__all__ = ["sim_eeg_master"]


def sim_eeg_master(
    n_trials: int = 20,
    n_time: int = 500,
    n_channels: int = 64,
    n_sources: int = 10,
    fs: float = 250.0,
    snr_neural_db: float = 5.0,
    snr_artifact_db: float = 0.0,
    drift_power_ratio: float = 0.5,
    target_freqs: Optional[Sequence[float]] = None,
    class_labels: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> dict:
    r"""Physics-constrained 3rd-order EEG tensor simulator.

    Pipeline:

    1. Generate sensor geometry and Laplacian-smoothed mixing
       (:func:`generate_geometry_mixing`).
    2. Generate trial-wise rotation matrices on :math:`SO(n)`
       (:func:`generate_drift_rotations`).
    3. For each trial, generate task ERP (Gabor) + VAR(2) background,
       add EOG / EMG / drift artifacts, and apply closed-loop SNR
       control measured against ``calc_ac_power`` (HP > 0.1 Hz).

    Class-dependent logic:

    - Class 1: 1.5x task amplitude, 0.8x background amplitude (ERD-like).
    - Class 0: baseline 1.0x / 1.0x.

    Each trial is calibrated with class 0 gains before applying its label.
    With the same random draws, the two classes have identical artifacts.
    Class 1 raises the task-to-background SNR by about 5.46 dB.

    Parameters
    ----------
    n_trials, n_time, n_channels, n_sources : int
        Tensor shape.
    fs : float
        Sampling rate in Hz, greater than 40 for the EMG filter.
    snr_neural_db, snr_artifact_db : float
        Class 0 task-to-background and neural-to-fast-artifact SNRs in dB.
        The second ratio applies to trials with fast artifacts.
    drift_power_ratio : float
        Drift AC power as a fraction of class 0 neural AC power.
    target_freqs : sequence of float, optional
        Per-source peak frequencies in Hz. Length must equal
        ``n_sources``. ``None`` -> uniform random in 8-20 Hz (or
        clipped to fs/2).
    class_labels : sequence of int, optional
        Per-trial labels in ``{0, 1}``. ``None`` -> alternating
        ``[0, 1, 0, 1, ...]``.
    seed : int, optional
        RNG seed (reproducible within Python; not byte-equivalent to R).
    verbose : bool, default True
        If True, print progress messages every 10 trials.

    Returns
    -------
    dict with keys
        ``data``     : (n_time, n_channels, n_trials) ndarray,
        ``geometry`` : dict from :func:`generate_geometry_mixing`,
        ``audit``    : list of dicts with per-trial component powers and SNRs,
        ``labels``   : (n_trials,) int ndarray,
        ``params``   : sampling rate, frequencies, seed and baseline settings.

    Notes
    -----
    The audit reports AC powers after applying the gains to each component:
    ``Task_Power``, ``Background_Power``, ``Neural_Power``, ``Fast_Artifact_Power``
    and ``Drift_Power``. ``Realized_SNR_Neural`` and ``Realized_SNR_Artifact``
    give the task-to-background and neural-to-fast-artifact ratios in dB.
    Undefined ratios are NaN.
    """
    for name, val in (
        ("n_trials", n_trials),
        ("n_time", n_time),
        ("n_channels", n_channels),
        ("n_sources", n_sources),
    ):
        if not np.isfinite(val) or val < 1 or val != int(val):
            raise ValueError(f"{name} must be a positive integer.")
    _check_artifact_fs(fs)
    if not np.isfinite(snr_neural_db):
        raise ValueError("snr_neural_db must be a single finite number.")
    if not np.isfinite(snr_artifact_db):
        raise ValueError("snr_artifact_db must be a single finite number.")
    if not (np.isfinite(drift_power_ratio) and drift_power_ratio >= 0):
        raise ValueError("drift_power_ratio must be a non-negative finite number.")
    n_trials = int(n_trials)
    n_time = int(n_time)
    n_channels = int(n_channels)
    n_sources = int(n_sources)

    rng = np.random.default_rng(seed)

    nyq = fs / 2.0
    if target_freqs is None:
        lower = min(8.0, nyq * 0.25)
        upper = min(20.0, nyq * 0.9)
        if lower <= 0 or upper <= 0 or lower >= upper:
            raise ValueError(
                "fs is too low for default target_freqs; please provide "
                "target_freqs in (0, fs/2)."
            )
        target_freqs_arr = rng.uniform(lower, upper, size=n_sources)
    else:
        target_freqs_arr = np.asarray(target_freqs, dtype=float)
        if target_freqs_arr.shape != (n_sources,):
            raise ValueError("target_freqs must have length n_sources.")
        if np.any(~np.isfinite(target_freqs_arr)) or np.any(
            (target_freqs_arr <= 0) | (target_freqs_arr >= nyq)
        ):
            raise ValueError("target_freqs must contain finite values in (0, fs/2).")

    if class_labels is None:
        labels_arr = np.tile([0, 1], (n_trials // 2) + 1)[:n_trials].astype(int)
    else:
        labels_arr = np.asarray(class_labels)
        if labels_arr.shape != (n_trials,):
            raise ValueError("class_labels must have length n_trials.")
        if not np.all(np.isin(labels_arr, [0, 1])):
            raise ValueError("class_labels must only contain 0 and 1.")
        labels_arr = labels_arr.astype(int)

    geo = generate_geometry_mixing(n_channels, n_sources, rng=rng)
    A_base = geo["A_base"]
    coords = geo["coords_sens"]
    rotations = generate_drift_rotations(n_sources, n_trials, rng=rng)
    var_system = setup_var2_system(n_sources, fs, target_freqs_arr, rng=rng)

    X_tensor = np.zeros((n_time, n_channels, n_trials), dtype=float)
    audit: List[dict] = []

    if verbose:
        print(f"Simulating {n_trials} trials...")

    for k in range(n_trials):
        if verbose and ((k + 1) % 10 == 0 or k == n_trials - 1):
            print(f"  trial {k + 1}/{n_trials}")
        A_k = A_base @ rotations[k]
        tau = float(rng.normal(0.0, 20.0))
        gamma = float(rng.lognormal(0.0, 0.1))
        S_task = sim_source_task(n_time, n_sources, fs, tau_ms=tau, gamma=gamma)
        S_bg = sim_source_var2(n_time, n_sources, var_system, rng=rng)

        # Calibrating after the class gains would cancel background attenuation.
        X_task = S_task @ A_k.T
        X_bg = S_bg @ A_k.T
        P_task = calc_ac_power(X_task, fs)
        P_bg = calc_ac_power(X_bg, fs)
        g_bg = np.sqrt(P_task / P_bg) * 10 ** (-snr_neural_db / 20.0) if P_bg > 0 else 0.0
        X_bg = g_bg * X_bg
        X_neural = X_task + X_bg
        P_ref = calc_ac_power(X_neural, fs)

        N_fast, N_drift = sim_artifacts(n_time, n_channels, fs, coords, rng=rng)
        P_fast = calc_ac_power(N_fast, fs)
        P_drift = calc_ac_power(N_drift, fs)
        g_art = np.sqrt(P_ref / P_fast) * 10 ** (-snr_artifact_db / 20.0) if P_fast > 0 else 0.0
        g_drift = np.sqrt(P_ref * drift_power_ratio / P_drift) if P_drift > 0 else 0.0

        cls = int(labels_arr[k])
        P_bg *= g_bg**2
        P_neural = P_ref
        if cls == 1:
            X_neural = 1.5 * X_task + 0.8 * X_bg
            P_task *= 1.5**2
            P_bg *= 0.8**2
            P_neural = calc_ac_power(X_neural, fs)
        X_final = X_neural + g_art * N_fast + g_drift * N_drift
        if not np.isfinite(X_final).all():
            raise ValueError("Non-finite EEG after SNR calibration.")
        X_tensor[:, :, k] = X_final

        P_fast *= g_art**2
        audit.append({
            "trial": k + 1,
            "class": cls,
            "Realized_SNR_Neural": (
                float(10 * np.log10(P_task / P_bg)) if P_task > 0 and P_bg > 0 else float("nan")
            ),
            "Task_Power": float(P_task),
            "Background_Power": float(P_bg),
            "Neural_Power": P_neural,
            "Fast_Artifact_Power": float(P_fast),
            "Drift_Power": float(g_drift**2 * P_drift),
            "Realized_SNR_Artifact": (
                float(10 * np.log10(P_neural / P_fast)) if P_neural > 0 and P_fast > 0 else float("nan")
            ),
        })

    return {
        "data": X_tensor,
        "geometry": geo,
        "audit": audit,
        "labels": labels_arr,
        "params": {
            "fs": float(fs),
            "target_freqs": target_freqs_arr,
            "seed": seed,
            "snr_neural_db": float(snr_neural_db),
            "snr_artifact_db": float(snr_artifact_db),
            "drift_power_ratio": float(drift_power_ratio),
        },
    }
