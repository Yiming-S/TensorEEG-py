.. meta::
   :description: Choose between E0, G0, G1 and G2 for generating synthetic EEG covariances. Use A0 when unlabeled target session data are available for alignment.

Choose a method
===============

Start with one symmetric positive-definite (SPD) covariance matrix per trial.
Keep the channel order fixed. With two sessions, use only training trials
as anchors and keep the test labels out of the augmentation step.

Which inputs do you have?
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - Function
     - Operation
     - Additional input
   * - :func:`augment_e0 <tensoreeg.augment_cov_amplitude_matched_euclidean>`
     - Add noise to the matrix entries and project back to SPD.
     - A reference noise scale for G0
   * - :func:`augment_g0 <tensoreeg.augment_cov_riemannian>`
     - Add symmetric Gaussian noise to each matrix logarithm.
     - A noise scale
   * - :func:`augment_g1 <tensoreeg.augment_cov_empirical_tangent>`
     - Estimate how the log matrices vary within each class and perturb them along those directions.
     - Source labels
   * - :func:`augment_g2 <tensoreeg.augment_cov_geodesic_mixup>`
     - Interpolate between same-class trials in log space.
     - Source labels
   * - :func:`augment_a0 <tensoreeg.augment_cov_alignment_riemannian>`
     - Transform each source covariance using the means of the two sessions.
     - Unlabeled target covariances

E0 and G0 accept optional labels and pass them to the output. G1 and G2
use the labels to choose the distribution or partner. With a single
anchor in a class, G1 falls back to an identity covariance in tangent
coordinates and G2 reuses that anchor.

If your protocol permits access to unlabeled target data, :doc:`align` explains
how to apply A0. It returns one matrix per source trial.

Check the size of a perturbation
--------------------------------

E0 searches for a noise scale that approximates the median distance from
G0 samples to their anchors. The final draw can miss the requested
tolerance. Inspect the diagnostics before describing a run as matched.

.. example::

   import tensoreeg as te

   anchors = te.data.load_example_anchors()
   control = te.augment_e0(anchors, n_aug=3, g0_sigma=0.15, seed=1001)
   check = control["diagnostic"]
   print(f'Ratio of achieved to target distance: {check["rho"]:.3f}')
   print("Within tolerance:", check["success"])

A ratio of 1 means the medians agree. The default relative tolerance is
10%. The :doc:`audit` guide compares all four methods using a common
reference.
