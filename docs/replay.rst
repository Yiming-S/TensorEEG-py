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

   ratio = group[0]["n_synthetic_per_anchor"]
   seed = group[0]["method_seed"]
   replay = te.replay_from_manifest(group, x, y)
   direct = te.augment_g2(x, y, n_aug=ratio, seed=seed)

   np.testing.assert_array_equal(replay["cov"], direct["cov"])
   print("Identical matrices:", len(replay["cov"]))

Replay checks the source labels and groups anchors by the class recorded
in each manifest row. Here the original stack
already follows that order. For a different trial order, use
``replay["anchors_used"]`` and the corresponding labels for the direct call.

Use another manifest
--------------------

Filter to a single dataset, subject, budget, resample and method.
Include one row for each expected class. Replay checks that each row has
``status="ok"`` and that rows agree on both seeds and the ratio. Trial
indices must be distinct and fill the recorded class budget.

By default :func:`~tensoreeg.replay_from_manifest` reads the number of
samples per anchor from ``n_synthetic_per_anchor``. A positive
``ratio_per_anchor`` overrides that count for a new run. Supply the
original perturbation scale or mixup parameter. R0 always returns an
empty synthetic stack. :doc:`A0 <align>` requires the target covariances.

The example verifies the package implementation. The study's E0 script
also used the companion G0 row's seed for the reference distance.
This package uses the E0 seed for the whole call.

Compare with R
--------------

Python keeps the entire 64-bit method seed. R preserves the original
digits and uses the remainder modulo 2 to the power of 31 for its
random number generator. To compare audit results, pass the same
anchor and synthetic matrices to both packages.
Convert Python's zero-based anchor indices to one-based indices in R.
