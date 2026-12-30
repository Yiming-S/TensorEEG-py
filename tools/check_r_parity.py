"""Compare the two checkouts on identical inputs.

Run python tools/check_r_parity.py ../TensorEEG from the Python repository.
Use --sync-anchors after regenerating the R examples to update the Python copy.
Requires Rscript and the Python package dependencies.
"""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tensoreeg as te  # noqa: E402


# Pass binary doubles to both implementations. A shared seed alone would
# generate different draws under R and NumPy.
R_CHECK = r"""
out <- commandArgs(trailingOnly = TRUE)[1]
for (name in c("utils", "cov_augmentation", "fidelity")) {
  source(file.path("R", paste0(name, ".R")))
}
x <- readRDS("inst/extdata/example_anchors.rds")
y <- readRDS("inst/extdata/example_labels.rds")
save_vector <- function(z, name, size = 8L) {
  writeBin(unlist(z), file.path(out, name), size = size, endian = "little")
}
save_vector(x, "anchors")
save_vector(y, "labels", 4L)
aligned <- augment_cov_alignment_riemannian(x[1:5], x[6:8])
stopifnot(aligned$diagnostic$source$converged, aligned$diagnostic$target$converged)
save_vector(aligned$cov, "A0")
draws <- list(
  E0 = augment_cov_amplitude_matched_euclidean(x, 3, 0.15, labels = y, seed = 1001),
  G0 = augment_cov_riemannian(x, 3, 0.15, labels = y, seed = 1002),
  G1 = augment_cov_empirical_tangent(x, y, 3, 0.15, seed = 1003),
  G2 = augment_cov_geodesic_mixup(x, y, 3, 1, seed = 1004)
)
for (code in names(draws)) {
  a <- draws[[code]]
  save_vector(a$cov, code)
  save_vector(a$anchor - 1L, paste0(code, ".indices"), 4L)
  report <- audit_covariance_fidelity(x, a$cov, a$anchor)
  fields <- c("log_euclidean_to_reference", "affine_invariant_to_reference",
              "eigenvalue_correlation", "trace_ratio", "condition_number_ratio",
              "anchor_perturbation_distance")
  save_vector(report[fields], paste0(code, ".metrics"))
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("r_checkout", type=Path)
    parser.add_argument("--sync-anchors", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        out = Path(tmp).resolve()
        subprocess.run(["Rscript", "--vanilla", "-", str(out)], input=R_CHECK,
                       text=True, cwd=args.r_checkout, check=True)

        def matrices(name):
            data = np.fromfile(out / name, dtype="<f8")
            return data.reshape(-1, 6, 6).transpose(0, 2, 1).copy()

        anchors = matrices("anchors")
        labels = np.fromfile(out / "labels", dtype="<i4")
        np.testing.assert_array_equal(labels, te.data.load_example_labels())
        with (args.r_checkout / "inst/extdata/example_manifest.csv").open() as r, \
                Path(te.data.example_manifest_path()).open() as py:
            if list(csv.reader(r)) != list(csv.reader(py)):
                raise ValueError("The bundled manifests differ.")
        if args.sync_anchors:
            np.savez_compressed(ROOT / "src/tensoreeg/data/example_anchors.npz",
                                anchors=anchors)
        np.testing.assert_array_equal(anchors, te.data.load_example_anchors())
        aligned = te.augment_a0(anchors[:5], anchors[5:])
        if not all(info["converged"] for info in aligned["diagnostic"].values()):
            raise ValueError("A0 failed to converge.")
        np.testing.assert_allclose(aligned["cov"], matrices("A0"), rtol=1e-9, atol=1e-12)
        print("A0: aligned matrices agree")
        for code in ("E0", "G0", "G1", "G2"):
            idx = np.fromfile(out / f"{code}.indices", dtype="<i4")
            audit = te.audit_covariance_fidelity(anchors, matrices(code), idx)
            keys = ("log_euclidean_to_reference", "affine_invariant_to_reference",
                    "eigenvalue_correlation", "trace_ratio", "condition_number_ratio",
                    "anchor_perturbation_distance")
            observed = np.array([audit[key] for key in keys])
            expected = np.fromfile(out / f"{code}.metrics", dtype="<f8")
            np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)
            print(f"{code}: max absolute difference {abs(observed - expected).max():.3g}")


if __name__ == "__main__":
    main()
