.. meta::
   :description: Align EEG covariances with unlabeled target data using A0 in TensorEEG-py. Keep target-informed alignment separate from source-only augmentation.

Align two sessions
==================

Use A0 when the evaluation protocol allows access to unlabeled target
covariances. It estimates a Riemannian mean for each session and applies
one linear transform to every source matrix. It preserves the source
trial count and order.

A controlled change of scale
-----------------------------

Here the target session is a copy of the source with every channel
amplitude doubled. All covariances therefore scale by four. Compare
the average sum of channel variances before and after alignment.

.. example::

   import numpy as np
   import tensoreeg as te

   source = te.data.load_example_anchors()
   target = 4.0 * source
   result = te.augment_a0(source, target)
   for side, info in result["diagnostic"].items():
       print(side, info["iterations"], info["converged"])
       assert info["residual"] <= result["params"]["tol"]
   aligned = result["cov"]

   def total_variance(stack):
       return np.trace(stack.mean(axis=0))

   for name, stack in [("Source", source), ("Aligned", aligned)]:
       ratio = total_variance(stack) / total_variance(target)
       print(f"{name} / target: {ratio:.3f}")
   assert aligned.shape == source.shape

A0 reduces the update size if the residual stops decreasing.
Inspect the source and target diagnostics before using the aligned matrices.
The function warns if either mean misses the requested tolerance.

The trace ratio checks this change of scale. In a real recording, many
different covariance matrices can have the same trace. To compare
their eigenvalues or distances as well, use the :doc:`audit`.

Report which target trials were available when computing the alignment.
A0 uses information from the target session even when all target labels
are hidden. Report its results separately from E0, G0, G1 and G2.
