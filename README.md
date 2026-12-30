# TensorEEG-py

**Physics-Constrained EEG Simulation and Covariance-Aware Augmentation (Python)**

<p align="center">
  <img src="docs/cover.svg"
       alt="TensorEEG cover: Simulate, SPD covariance, augmentation footprint, fidelity audit"
       width="100%">
</p>

[![Python](https://img.shields.io/badge/python-%E2%89%A53.9-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25779241.svg)](https://doi.org/10.5281/zenodo.25779241)
[![Tests](https://github.com/Yiming-S/TensorEEG-py/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yiming-S/TensorEEG-py/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.10.1-orange)](pyproject.toml)
[![R sibling](https://img.shields.io/badge/R-TensorEEG-yellow)](https://github.com/Yiming-S/TensorEEG)

[Documentation](https://yiming-s.github.io/TensorEEG-py/) · [Function reference](https://yiming-s.github.io/TensorEEG-py/api.html) · [Tutorials](https://yiming-s.github.io/TensorEEG-py/audit.html) · [R package](https://yiming-s.github.io/TensorEEG/)

TensorEEG-py is the Python port of the [TensorEEG R
package](https://github.com/Yiming-S/TensorEEG). It does two things
end-to-end:

1. **Simulate** physically-consistent synthetic EEG as a 3rd-order
   tensor $\mathcal{X} \in \mathbb{R}^{T \times C \times K}$ with
   volume-conduction geometry, structured oscillations, and
   trial-wise manifold drift.
2. **Audit** covariance-level data augmentation for cross-session BCI
   transfer through a covariance-aware augmentation family
   (E0 / G0 / G1 / G2 / A0), a six-metric covariance fidelity audit,
   and a shared manifest format for replay in R and Python.

TensorEEG-py implements the covariance augmentation methods evaluated in
Yiming Shen's [Covariance-Aware Augmentation for Cross-Session BCI: A Multi-Dataset Evaluation](https://doi.org/10.3390/sym18121952),
published in *Symmetry* in 2026. The study's code archive contains the
Python scripts used for the published experiments.

---

## Why a Python sibling?

The R package is canonical; TensorEEG-py mirrors its full API so that:

- **Python pipelines** (PyTorch / scikit-learn / pyriemann / MOABB) can
  consume the same simulation and audit primitives without an R-Python
  bridge,
- the study's `scripts/protocol/` driver and any user's R or
  Python audit can talk to each other through a shared
  `calibration_manifest.csv` schema,
- a reviewer can compare a manifest replay with a direct seeded call in Python.

NumPy and R use different random number generators. For a direct
comparison of fidelity metrics, give both packages the same anchor
and synthetic matrices and adjust the index base for each language.

---

## Changes in 0.10.1

Recompute simulations and E0 samples when moving from 0.10.0. The simulator
now preserves the class-specific task and background amplitudes. E0 returns
the samples it calibrated. A0 reports convergence for each session, and G1
reuses one factorization per class. Covariance distances and ratios now
handle small physical units. Replay checks the trial labels, counts, seeds
and status before generating samples.

Both packages now ship the same eight example matrices. The Python examples
use the R reference data from this version onward. To reproduce a run,
record the package version, language, input matrices, parameters and seed.

## Features

| Module | Functions | What they do |
|---|---|---|
| `tensoreeg.augmentation` | `augment_cov_amplitude_matched_euclidean` (E0), `augment_cov_riemannian` (G0), `augment_cov_empirical_tangent` (G1), `augment_cov_geodesic_mixup` (G2), `augment_cov_alignment_riemannian` (A0) + short aliases `augment_e0/g0/g1/g2/a0` | Four ways to generate synthetic covariance matrices and one method for aligning sessions |
| `tensoreeg.fidelity` | `audit_covariance_fidelity` + 6 standalone metrics | Six-metric audit, raw + dimension-normalised |
| `tensoreeg.manifest` | `read_calibration_manifest`, `replay_from_manifest` | Read the per-cell manifest CSV and reconstruct the synthetic stack byte-equivalently in Python |
| `tensoreeg.simulation` | `sim_eeg_master`, `sim_multirun_session`, `generate_geometry_mixing`, `generate_drift_rotations`, `setup_var2_system`, `sim_source_var2`, `sim_source_task`, `sim_artifacts` | Full SimEEG generator: Fibonacci-grid hemispherical sensors, Tikhonov-Laplacian volume conduction, OU/AR(1) or fBm manifold drift, VAR(2) backgrounds, Gabor task ERP, EOG/EMG/drift artifacts, closed-loop SNR |
| `tensoreeg.spd` | `spd_logm`, `spd_expm`, `spd_project`, `log_euclidean_distance`, `affine_invariant_distance`, `vech_log`, `unvech` | Numerical SPD primitives that all of the above are built on |
| `tensoreeg.visualization` | `plot_topomap`, `plot_run_drift`, `plot_sim_dashboard` | Optional matplotlib helpers (install with `python -m pip install ".[plot]"` from the repository root) |
| `tensoreeg.data` | `load_example_anchors`, `load_example_labels`, `example_manifest_path` | Eight 6 x 6 SPD anchors + a 10-row demo manifest CSV |

---

## Installation

```bash
# Install the current source from GitHub
python -m pip install git+https://github.com/Yiming-S/TensorEEG-py.git

# For development, install an editable checkout instead
git clone https://github.com/Yiming-S/TensorEEG-py.git
cd TensorEEG-py
python -m pip install -e ".[dev]"
```

Hard runtime dependencies are NumPy >= 1.21 and SciPy >= 1.7. The
`[plot]` extra pulls matplotlib for the visualisation helpers; `[test]`
pulls pytest.

---

## Quick start

The shortest end-to-end audit you can run after installation. No
external data required --- the bundled `example_anchors` is enough.

```python
import tensoreeg as te

anchors = te.data.load_example_anchors()   # (8, 6, 6) SPD
labels  = te.data.load_example_labels()    # (8,) class labels {0, 1}

# 1. Augment the anchors four ways.
aug_e0 = te.augment_e0(anchors, n_aug=3, g0_sigma=0.15, labels=labels, seed=1001)
aug_g0 = te.augment_g0(anchors, n_aug=3, sigma=0.15,    labels=labels, seed=1002)
aug_g1 = te.augment_g1(anchors, labels, n_aug=3, sigma=0.15,        seed=1003)
aug_g2 = te.augment_g2(anchors, labels, n_aug=3, beta_alpha=1.0,    seed=1004)

# 2. Run the six-metric fidelity audit on each.
def le(a):
    return te.audit_covariance_fidelity(
        anchors, a["cov"], a["anchor"]
    )["normalized"]["log_euclidean"]

print({name: round(le(a), 4) for name, a in
       [("E0", aug_e0), ("G0", aug_g0), ("G1", aug_g1), ("G2", aug_g2)]})
# {'E0': 0.6199, 'G0': 0.6162, 'G1': 0.6027, 'G2': 0.4993}
```

Lower values indicate smaller distances to the mean of all eight anchors.
The [published study](https://doi.org/10.3390/sym18121952) also assessed
class-specific references, held-out source trials and decoding accuracy.

---

## The four pieces

### Simulate

`tensoreeg.sim_eeg_master` generates a 3rd-order tensor
$\mathcal{X} \in \mathbb{R}^{T \times C \times K}$ from a
physically-constrained generative process:

- **Volume-conduction physics.** Sources are placed on a Fibonacci grid
  on the unit sphere and projected through a forward mixing matrix
  regularised with Tikhonov smoothing on a normalised graph Laplacian.
- **Manifold drift.** Trial-to-trial non-stationarity is modelled as a
  geodesic walk on $SO(n)$, with the angle path driven by an
  OU/AR(1) process by default or a fractional Brownian path
  (`process="fbm"` in `generate_drift_rotations`).
- **Power calibration.** After removing channel means, the simulator uses
  class 0 to calibrate power. Class 1 multiplies task amplitude by 1.5 and
  background amplitude by 0.8. The artifacts keep their baseline gains.
  With default settings the neural SNR is 5 dB in class 0 and about
  10.46 dB in class 1. The 20 Hz EMG filter requires `fs > 40` Hz.

```python
sim = te.sim_eeg_master(
    n_trials=20, n_time=500, n_channels=64, n_sources=10,
    fs=250.0, snr_neural_db=5.0, target_freqs=None,
    seed=42, verbose=False,
)
sim["data"].shape    # (500, 64, 20)
sim["audit"]         # list of dicts with realised SNR per trial
```

### Augment

Four methods generate synthetic matrices. A0 aligns the original trials.

| Code | Function | Operation |
|---|---|---|
| **E0** | `augment_e0` | Add Euclidean noise and calibrate the median distance to the G0 target |
| **G0** | `augment_g0` | Isotropic tangent jitter at each anchor; legacy log-Euclidean baseline |
| **G1** | `augment_g1` | Class-aware Gaussian in tangent coordinates with Ledoit--Wolf shrinkage |
| **G2** | `augment_g2` | Log-Euclidean interpolation between two anchors of the same class |
| **A0** | `augment_a0` | Transductive Riemannian alignment of source covariances to the (unlabeled) target session mean |

E0 and G0 can use unlabeled source covariances. G1 and G2 require class
labels. A0 also needs an unlabeled target session. Check the E0 diagnostic
for the achieved ratio and the A0 diagnostics for both residuals. A warning
indicates that a requested tolerance was missed.

### Audit

```python
res = te.audit_covariance_fidelity(anchors, aug_g2["cov"], aug_g2["anchor"])
res.keys()
# dict_keys(['n_synthetic',
#            'log_euclidean_to_reference',
#            'affine_invariant_to_reference',
#            'eigenvalue_correlation',
#            'trace_ratio', 'condition_number_ratio',
#            'anchor_perturbation_distance',
#            'normalized'])
res["normalized"].keys()
# dict_keys(['log_euclidean', 'affine_invariant',
#            'anchor_perturbation', 'feature_dim'])
```

Every distance is reported dimension-normalised by
$\sqrt{p(p+1)/2}$ so audits across datasets with different
channel counts can be compared. The six standalone metric
functions (`cov_logeuclidean_distance`, `cov_affine_invariant_distance`,
`cov_eigenvalue_correlation`, `cov_trace_ratio`, `cov_condition_ratio`,
`cov_anchor_perturbation_distance`) are exported individually if you
want to mix them into a custom pipeline.

### Replay

```python
manifest = te.read_calibration_manifest(te.data.example_manifest_path())
g2_group = [r for r in manifest if r["method_code"] == "G2"]

result = te.replay_from_manifest(
    g2_group,
    source_cov_list=anchors,
    source_labels=labels,
    g2_beta_alpha=1.0,
)
# The manifest supplies both the seed and the number of samples per anchor.
assert result["cov"].shape == (24, 6, 6)
```

A0 is intentionally not replayable from manifest seeds alone (it needs
the target session covariances), so it raises `NotImplementedError`
with a pointer to `augment_a0`.

---

## Examples

```bash
python examples/covariance_audit.py    # E0/G0/G1/G2 fidelity ranking demo
python examples/manifest_replay.py     # seeded replay in Python
python examples/sim_eeg_demo.py        # SimEEG simulator + multirun session
```

The first script demonstrates four augmentation methods from
[Shen (2026)](https://doi.org/10.3390/sym18121952) on the eight bundled
anchors. The second reads the bundled
manifest CSV and verifies byte-equivalent replay against direct seeded
calls. The third runs the full simulation pipeline, optionally
producing a matplotlib validation dashboard if matplotlib is
installed.

---

## Testing

```bash
python -m pip install -e ".[test]"
pytest -q
```

To compare all six metrics on identical matrices, place the R and Python
checkouts side by side. With Rscript available, run
`python tools/check_r_parity.py ../TensorEEG` from the Python checkout.

---

## Cross-language with TensorEEG (R)

| What you want | Where it lives |
|---|---|
| The covariance-audit pipeline in R | [TensorEEG R package](https://github.com/Yiming-S/TensorEEG) |
| The same pipeline in Python | this package |
| Python protocol driver that produces `calibration_manifest.csv` | `scripts/protocol/` in the study's code archive |
| Published multi-dataset evaluation | [Shen (2026), *Symmetry*, 18(12), 1952](https://doi.org/10.3390/sym18121952) |

The two language ports keep their public function names aligned
(`augment_cov_*`, `audit_covariance_fidelity`,
`read_calibration_manifest`, `replay_from_manifest`,
`sim_eeg_master`, ...). Manifest CSVs round-trip without translation.
A reviewer can run the R audit, send you the manifest, and you can
replay it in Python and check fidelity numbers without leaving your
environment.

---

## Citation

For the current 0.10.1 source, cite the published article and record your
Git commit. The following software citation applies to the archived 0.10.0 release.

> Shen, Y. (2026). *TensorEEG-py* (v0.10.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25779242](https://doi.org/10.5281/zenodo.25779242)

[All versions on Zenodo](https://doi.org/10.5281/zenodo.25779241) · [GitHub release](https://github.com/Yiming-S/TensorEEG-py/releases/tag/v0.10.0)

If you use TensorEEG-py in published work, please cite the
[article](https://doi.org/10.3390/sym18121952) and the software version you used.

```bibtex
@article{Shen2026Covariance,
  author  = {Shen, Yiming},
  title   = {Covariance-Aware Augmentation for Cross-Session {BCI}: A Multi-Dataset Evaluation},
  journal = {Symmetry},
  year    = {2026},
  volume  = {18},
  number  = {12},
  pages   = {1952},
  doi     = {10.3390/sym18121952},
  url     = {https://doi.org/10.3390/sym18121952}
}

@software{ShenTensorEEGpy2026,
  author    = {Shen, Yiming},
  title     = {{TensorEEG-py}},
  version   = {0.10.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25779242},
  url       = {https://doi.org/10.5281/zenodo.25779242}
}
```

---

## References

Shen, Y. (2026). Covariance-Aware Augmentation for Cross-Session BCI: A Multi-Dataset Evaluation.
*Symmetry, 18*(12), 1952. [https://doi.org/10.3390/sym18121952](https://doi.org/10.3390/sym18121952)

### Background

1. Harshman, R. A. (1972). *PARAFAC2: Mathematical and technical
   notes*. UCLA Working Papers in Phonetics.
2. Pennec, X., Fillard, P., Ayache, N. (2006). A Riemannian framework
   for tensor computing. *Int. J. Comput. Vis.*, 66(1), 41--66.
3. Arsigny, V., Fillard, P., Pennec, X., Ayache, N. (2007). Geometric
   means in a novel vector space structure on symmetric positive-
   definite matrices. *SIAM J. Matrix Anal. Appl.*, 29(1), 328--347.
4. Barachant, A., Bonnet, S., Congedo, M., Jutten, C. (2011).
   Multiclass brain-computer interface classification by Riemannian
   geometry. *IEEE Transactions on Biomedical Engineering*, 59(4),
   920--928.
5. Mandelbrot, B. B., Van Ness, J. W. (1968). Fractional Brownian
   motions, fractional noises and applications. *SIAM Review*, 10(4),
   422--437.
6. Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for
   large-dimensional covariance matrices. *Journal of Multivariate
   Analysis*, 88(2), 365--411.
7. Higham, N. J. (2008). *Functions of Matrices: Theory and
   Computation*. SIAM.
8. Chung, F. R. K. (1997). *Spectral Graph Theory*. American
   Mathematical Society.
9. Nunez, P. L., Srinivasan, R. (2006). *Electric Fields of the
   Brain: The Neurophysics of EEG* (2nd ed.). Oxford University Press.

---

## License

MIT. See [LICENSE](LICENSE).

---

**Maintainer:** [Yiming Shen](https://yimings.com.cn) · ORCID [0009-0004-6282-3755](https://orcid.org/0009-0004-6282-3755) · Project page: [yimings.com.cn/portfolio/2026-python-package-tensoreeg-py/](https://yimings.com.cn/portfolio/2026-python-package-tensoreeg-py/)
