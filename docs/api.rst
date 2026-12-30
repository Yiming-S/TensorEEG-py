.. meta::
   :description: Python API for TensorEEG-py, including simulation, covariance augmentation, fidelity metrics, manifest replay, SPD utilities and plots.

All functions
=============

Import ``tensoreeg as te`` to use the top-level functions. The data
helpers live in ``te.data``. Import ``tensoreeg.visualization`` separately
for the plotting functions.

.. contents:: On this page
   :local:
   :depth: 1

.. currentmodule:: tensoreeg

Simulation
----------

.. autofunction:: sim_eeg_master
.. autofunction:: sim_multirun_session
.. autofunction:: tensor_to_cov
.. autofunction:: generate_geometry_mixing
.. autofunction:: generate_drift_rotations
.. autofunction:: setup_var2_system
.. autofunction:: sim_source_var2
.. autofunction:: sim_source_task
.. autofunction:: sim_artifacts
.. autofunction:: calc_ac_power

Augmentation and alignment
--------------------------

The short names ``augment_e0``, ``augment_g0``, ``augment_g1``, ``augment_g2``
and ``augment_a0`` are aliases of the five functions below, in order.
See :doc:`choose` for the input requirements.

.. autofunction:: augment_cov_amplitude_matched_euclidean
.. autofunction:: augment_cov_riemannian
.. autofunction:: augment_cov_empirical_tangent
.. autofunction:: augment_cov_geodesic_mixup
.. autofunction:: augment_cov_alignment_riemannian

Fidelity
--------

.. autofunction:: audit_covariance_fidelity
.. autofunction:: cov_logeuclidean_distance
.. autofunction:: cov_affine_invariant_distance
.. autofunction:: cov_anchor_perturbation_distance
.. autofunction:: cov_eigenvalue_correlation
.. autofunction:: cov_trace_ratio
.. autofunction:: cov_condition_ratio

Manifest
--------

.. autodata:: MANIFEST_COLUMNS
.. autofunction:: read_calibration_manifest
.. autofunction:: replay_from_manifest

Matrices and kernels
--------------------

.. autofunction:: ensure_symmetric
.. autofunction:: spd_logm
.. autofunction:: spd_expm
.. autofunction:: spd_project
.. autofunction:: log_euclidean_distance
.. autofunction:: affine_invariant_distance
.. autofunction:: vech_log
.. autofunction:: unvech
.. autofunction:: rbf_kernel

Example data
------------

.. autofunction:: tensoreeg.data.load_example_anchors
.. autofunction:: tensoreeg.data.load_example_labels
.. autofunction:: tensoreeg.data.example_manifest_path

Plots
-----

Install the optional Matplotlib dependency with ``python -m pip install "matplotlib>=3.4"``.

.. autofunction:: tensoreeg.visualization.plot_topomap
.. autofunction:: tensoreeg.visualization.plot_run_drift
.. autofunction:: tensoreeg.visualization.plot_sim_dashboard
