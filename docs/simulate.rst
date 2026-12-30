.. meta::
   :description: Simulate six-channel EEG trials in Python and convert a time by channel by trial array into one regularized covariance matrix per trial.

Simulate EEG trials
===================

The simulator mixes task signals and background activity at the sensors.
The mixing changes from trial to trial. The example generates eight
trials, each with six channels and 250 samples at 250 Hz.

.. example::
   :plot: Six simulated channel traces for the first trial, each centered and scaled by its own standard deviation.
   :figure: traces
   :caption: Each trace shows one channel of trial 0. Centering and scaling apply only to the plot. The covariance calculation uses the original signal.

   import numpy as np
   import tensoreeg as te

   sim = te.sim_eeg_master(
       n_trials=8, n_time=250, n_channels=6, n_sources=4,
       fs=250.0, seed=42, verbose=False,
   )
   eeg = sim["data"]
   cov = te.tensor_to_cov(eeg, ridge=1e-6)
   print("EEG:", eeg.shape)
   print("Covariances:", cov.shape)
   print("Labels:", sim["labels"])
   snr = np.array([row["Realized_SNR_Neural"] for row in sim["audit"]])
   print("Task-to-background SNR (dB):", snr.round(2))
   assert np.linalg.eigvalsh(cov).min() > 0

The simulator returns an array ordered by **time, channel, trial**.
The covariance stack is ordered by **trial, channel, channel**.
By default, :func:`~tensoreeg.tensor_to_cov` centers each channel within
each trial and adds ``ridge`` to the diagonal. The assertion checks the
smallest eigenvalue across all eight matrices.

The simulator sets the baseline signal-to-noise ratio (SNR) before applying
class gains. Class 1 multiplies task amplitude by 1.5 and background amplitude
by 0.8, increasing the SNR by about 5.46 dB. Fast artifacts and drift keep
their baseline gains. Sampling rates must exceed 40 Hz for the EMG filter.

Use a recording
---------------

If your recording has shape ``(trials, channels, samples)``, call
``te.tensor_to_cov(recording.transpose(2, 1, 0))``. Keep one label per
trial in the same order. Split training and test trials before generating
synthetic samples. Fit any data-dependent preprocessing on the training split.

Inspect a simulation
--------------------

The ``audit`` entry in the simulation result records trial-level signal
and noise measurements. The separate :doc:`covariance audit <audit>`
compares synthetic matrices with reference matrices after augmentation.
Use :func:`~tensoreeg.sim_multirun_session` for a simulation with multiple runs.
