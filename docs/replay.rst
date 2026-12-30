.. meta::
   :description: Replay a seeded G2 augmentation from a calibration manifest, check source labels and verify that the replay agrees with a direct Python call.

Replay a calibration manifest
=============================

A manifest records the trial indices and method seed for each calibration
run. Keep the original covariance stack in trial order. The bundled
manifest has one dataset, subject, budget and resample, with two rows
per method, one for each class.

Verify a seeded call
--------------------

.. example::

   import numpy as np
   import tensoreeg as te

   x = te.data.load_example_anchors()
   y = te.data.load_example_labels()
   rows = te.read_calibration_manifest(te.data.example_manifest_path())
   group = [row for row in rows if row["method_code"] == "G2"]

   for row in group:
       assert np.all(y[row["real_trial_ids"]] == row["class_label"])
   ratio = group[0]["n_synthetic_per_anchor"]
   seed = group[0]["method_seed"]
   replay = te.replay_from_manifest(group, x, y, ratio_per_anchor=ratio)
   direct = te.augment_g2(x, y, n_aug=ratio, seed=seed)

   np.testing.assert_array_equal(replay["cov"], direct["cov"])
   print("Identical matrices:", len(replay["cov"]))

The example checks the source labels explicitly. Replay groups anchors
by the class recorded in each manifest row. Here the original stack
already follows that order. For a different trial order, use
``replay["anchors_used"]`` and the corresponding labels for the direct call.

Use another manifest
--------------------

Filter to a single dataset, subject, budget, resample and method.
Check the recorded seed and ratio across the rows. Pass the original
augmentation settings, including the perturbation scale or mixup
parameter, to :func:`~tensoreeg.replay_from_manifest`.
R0 represents the original data alone and returns an empty synthetic stack.
:doc:`A0 <align>` requires the target covariances.

Compare with R
--------------

The two packages use different random number generators. To compare
audit results, pass the same anchor and synthetic matrices to both.
Convert Python's zero-based anchor indices to one-based indices in R.
