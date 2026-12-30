.. meta::
   :description: Compare four EEG covariance augmentation methods on the same eight anchors. Read six fidelity measures and distinguish distance to a reference from displacement of an anchor.

Audit covariance fidelity
=========================

How far did a synthetic trial move from its own anchor? How far is it
from the center of the entire set? These two distances answer different
questions. A sample can move far from its anchor toward the center.

Compare four methods
--------------------

Each call below generates three samples per anchor. All calls use the
same eight source matrices, and all four audits use the arithmetic
mean of those matrices as the reference.

.. example::
   :plot: Paired horizontal bars for each method show normalized log-Euclidean distances to the common reference and to each sample’s anchor.
   :figure: distances
   :caption: Both distances use the same units and normalization. These values describe the bundled example.

   import tensoreeg as te

   x = te.data.load_example_anchors()
   y = te.data.load_example_labels()
   samples = {
       "E0": te.augment_e0(x, 3, g0_sigma=0.15, seed=1001),
       "G0": te.augment_g0(x, 3, sigma=0.15, seed=1002),
       "G1": te.augment_g1(x, y, 3, sigma=0.15, seed=1003),
       "G2": te.augment_g2(x, y, 3, beta_alpha=1.0, seed=1004),
   }

   results = {}
   print("    Reference   Anchor")
   for name, sample in samples.items():
       report = te.audit_covariance_fidelity(
           x, sample["cov"], sample["anchor"]
       )
       d = report["normalized"]
       results[name] = d
       print(f'{name}  {d["log_euclidean"]:9.4f}  '
             f'{d["anchor_perturbation"]:7.4f}')

For six channels, the upper triangle has 21 distinct entries.
The ``normalized`` results divide each distance by the square root
of 21. The top-level fields keep the original units.

Interpret the six measures
--------------------------

- **Log-Euclidean distance** and **affine-invariant distance** measure
  the distance from each synthetic matrix to the reference and then
  average the results.
- **Anchor perturbation distance** averages the log-Euclidean distance
  from each synthetic matrix to its own anchor.
- **Eigenvalue correlation** compares the sorted eigenvalues of the
  mean synthetic matrix and the reference. It is undefined when either
  spectrum is constant.
- **Trace ratio** and **condition number ratio** divide the respective
  value for the mean synthetic matrix by that for the reference. A ratio
  of 1 means those values agree.

Compare within each class
-------------------------

Use each class's original mean as its reference. Keep the full anchor
stack so the indices stay valid. This example gives both classes equal
weight when averaging the two distances.

.. example::

   import numpy as np
   import tensoreeg as te

   x = te.data.load_example_anchors()
   y = te.data.load_example_labels()
   aug = te.augment_g2(x, y, n_aug=3, seed=1004)
   distances = []
   for label in np.unique(y):
       keep = aug["labels"] == label
       report = te.audit_covariance_fidelity(
           x, aug["cov"][keep], aug["anchor"][keep],
           reference=x[y == label].mean(axis=0),
       )
       distances.append(report["normalized"]["log_euclidean"])
   print(f"Class average: {np.mean(distances):.4f}")

A smaller distance indicates closer agreement with the chosen reference.
Assess decoding accuracy separately on held-out trials.
