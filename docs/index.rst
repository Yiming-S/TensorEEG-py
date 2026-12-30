.. meta::
   :description: Simulate EEG trials in Python, augment trial covariances and measure how closely the synthetic matrices match their source data. Run the first example with bundled data.

EEG simulation and covariance augmentation in Python
====================================================

.. toctree::
   :hidden:
   :caption: Start

   Overview <self>
   Choose a method <choose>
   Cite <cite>

.. toctree::
   :hidden:
   :caption: Guides

   Simulate EEG <simulate>
   Audit fidelity <audit>
   Replay a manifest <replay>
   Align sessions <align>

.. toctree::
   :hidden:
   :caption: Reference

   All functions <api>

TensorEEG-py generates EEG trials and converts each trial into a matrix that
describes how its channels vary together. If you already have covariance
matrices, you can start there. Four methods generate synthetic matrices,
and six measures show how the samples differ from the originals.

Install
-------

Use Python 3.9 or later with Git installed. This command installs
TensorEEG-py 0.10.1 from GitHub with NumPy and SciPy.

.. code-block:: sh

   python -m pip install git+https://github.com/Yiming-S/TensorEEG-py.git@v0.10.1

The Python and R packages now share the same eight example matrices.
Recompute results that rely on the earlier Python example data, simulated
trials or calibrated E0 draws. See :doc:`cite` for the version DOI.

Mix two trials from the same class
----------------------------------

The package includes eight six-channel covariance matrices, four per class.
Each original matrix serves as an **anchor**. For every anchor, G2 selects
a partner from the same class and mixes the two in matrix log space.

.. example::
   :plot: A six-channel covariance matrix, a synthetic G2 sample and its partner, drawn on the same color scale.
   :figure: mixup
   :caption: The first synthetic sample lies between its anchor and partner in log space. Each square shows one pair of channels.

   import tensoreeg as te

   anchors = te.data.load_example_anchors()
   labels = te.data.load_example_labels()
   mix = te.augment_g2(anchors, labels, n_aug=3, seed=1004)

   print("Synthetic matrices:", mix["cov"].shape)
   print("First pair:", int(mix["anchor"][0]),
         int(mix["trace"]["partner"][0]))
   print(f'Partner weight: {mix["trace"]["alpha"][0]:.2f}')

The first dimension counts the 24 synthetic samples. The other two
dimensions index the six channels. The returned ``anchor`` and ``partner``
indices start at zero.

Next steps
----------

- :doc:`Choose a method <choose>` based on the labels and sessions available.
- :doc:`Simulate EEG <simulate>` or convert your own recordings to covariance matrices.
- :doc:`Compare four methods <audit>` using the same eight anchors.
- :doc:`Replay a call <replay>` from the bundled calibration file.

The methods are described in `Shen (2026) <https://doi.org/10.3390/sym18121952>`__.
The study's code archive contains the scripts used for the published experiments.
