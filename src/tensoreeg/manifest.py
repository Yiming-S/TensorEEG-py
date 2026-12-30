"""Calibration-manifest reading and seeded replay.

The ``scripts/protocol/`` driver in the code archive for Shen (2026)
(https://doi.org/10.3390/sym18121952) writes a CSV that records, for every
``(dataset, subject, budget, resample, method, class)`` row,

- the source-trial ids that served as anchors (0-based, JSON list),
- a per-method seed,
- the augmentation ratio,
- a ``target_session_ids_used`` flag for the leakage audit.

:func:`read_calibration_manifest` parses the CSV with the standard library.
:func:`replay_from_manifest` reproduces a direct Python call with the same
ordered inputs, settings and seed. R uses a different random number generator.
"""

from __future__ import annotations

import csv
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from . import augmentation
from .augmentation._common import CovStack, coerce_cov_stack, coerce_labels

__all__ = [
    "MANIFEST_COLUMNS",
    "read_calibration_manifest",
    "replay_from_manifest",
]


MANIFEST_COLUMNS: List[str] = [
    "dataset",
    "subject",
    "budget_per_class",
    "resample_id",
    "method_code",
    "class_label",
    "n_real_trials",
    "real_trial_ids",
    "real_seed",
    "method_seed",
    "n_synthetic_per_anchor",
    "target_session_ids_used",
    "status",
    "notes",
]


_INTEGER_FIELDS = (
    "subject", "budget_per_class", "resample_id", "class_label",
    "n_real_trials", "real_seed", "method_seed", "n_synthetic_per_anchor",
)


def _parse_int_list(s: str) -> List[int]:
    try:
        ids = json.loads(s)
    except (TypeError, ValueError) as exc:
        raise ValueError("real_trial_ids must be a JSON list of integers.") from exc
    if not isinstance(ids, list) or any(type(i) is not int for i in ids):
        raise ValueError("real_trial_ids must be a JSON list of integers.")
    return ids


def _coerce_int(value, name: str) -> int:
    # Protocol seeds can span all 64 bits. Never pass their digits through float.
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]+(?:\.0+)?", value.strip()):
        return int(value.split(".")[0])
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)) and value.is_integer():
        if name in ("real_seed", "method_seed") and abs(value) >= 2**53:
            raise ValueError(f"{name} above 2^53 - 1 requires integer or decimal text input.")
        return int(value)
    raise ValueError(f"manifest column {name!r} value {value!r} is not an integer.")


def read_calibration_manifest(path: Union[str, os.PathLike]) -> List[Dict]:
    """Read a calibration-manifest CSV and return a list of row dicts.

    Each returned dict has the keys in :data:`MANIFEST_COLUMNS`, with
    ``real_trial_ids`` parsed into a Python list of ints and integer
    columns parsed directly as ``int`` to preserve 64-bit seeds. The
    reader keeps ``method_code``, ``status`` and ``target_session_ids_used``
    as strings.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"manifest file not found: {path}")
    rows: List[Dict] = []
    with open(path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"manifest at {path} is empty.")
        missing = [c for c in MANIFEST_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"manifest is missing required columns: {', '.join(missing)}"
            )
        for raw in reader:
            row: Dict = {name: raw[name] for name in MANIFEST_COLUMNS}
            for name in _INTEGER_FIELDS:
                row[name] = _coerce_int(raw[name], name)
            row["real_trial_ids"] = _parse_int_list(raw["real_trial_ids"])
            rows.append(row)
    return rows


def _filter_group(
    manifest: List[Dict],
    method_code: Optional[str] = None,
    subject: Optional[int] = None,
    budget_per_class: Optional[int] = None,
    resample_id: Optional[int] = None,
    dataset: Optional[str] = None,
) -> List[Dict]:
    """Convenience filter for picking out the rows of one manifest cell.

    Returns the rows (one per class) that match the supplied keys.
    """
    out = list(manifest)
    if dataset is not None:
        out = [r for r in out if r["dataset"] == dataset]
    if subject is not None:
        out = [r for r in out if r["subject"] == subject]
    if budget_per_class is not None:
        out = [r for r in out if r["budget_per_class"] == budget_per_class]
    if resample_id is not None:
        out = [r for r in out if r["resample_id"] == resample_id]
    if method_code is not None:
        out = [r for r in out if r["method_code"] == method_code]
    return out


def replay_from_manifest(
    manifest_group: List[Dict],
    source_cov_list: CovStack,
    source_labels: Sequence,
    ratio_per_anchor: Optional[int] = None,
    g0_sigma: float = 0.15,
    g1_sigma: float = 0.15,
    g2_beta_alpha: float = 1.0,
) -> dict:
    """Replay one ``(dataset, subject, budget, resample, method)`` cell.

    Parameters
    ----------
    manifest_group : list of dict
        Rows for a single cell (typically one row per class label).
        Filter using :func:`read_calibration_manifest` plus a list
        comprehension.
    source_cov_list : list of (p, p) ndarray, or (n_src, p, p) ndarray
        Source-session SPD covariances, indexed by trial id (Python uses
        0-based indexing, which matches the manifest convention).
    source_labels : sequence
        Labels for the source covariances (length ``n_src``).
    ratio_per_anchor : int, optional
        Use the recorded ``n_synthetic_per_anchor`` by default. A positive
        integer overrides that ratio for a new run. R0 always returns
        zero synthetic samples.
    g0_sigma, g1_sigma : float, default 0.15
        Tangent perturbation scales for G0 / G1 / E0.
    g2_beta_alpha : float, default 1.0
        Symmetric Beta concentration used by G2 mixup.

    Returns
    -------
    result : dict
        Same shape as the underlying augmentation routine, plus an
        ``anchors_used`` field listing the actual anchor covariances
        consumed by this cell. ``params["method_seed"]`` preserves the
        full integer seed recorded in the manifest.

    Raises
    ------
    ValueError
        If rows differ in seeds or ratio, contain a failed status, duplicate
        a class or trial, or disagree with the trial counts, class budget,
        source labels or supported method codes.
    NotImplementedError
        For ``method_code == "A0"`` (transductive; cannot be replayed
        from seed alone).
    """
    if not manifest_group:
        raise ValueError("manifest_group must be a non-empty list of row dicts.")
    required = {"dataset", "method_code", "status", "real_trial_ids", *_INTEGER_FIELDS}
    rows = []
    for row in manifest_group:
        missing = required.difference(row)
        if missing:
            raise ValueError(f"manifest is missing required columns: {', '.join(sorted(missing))}")
        # Validate caller-edited rows without mutating the original manifest.
        parsed = dict(row)
        for key in _INTEGER_FIELDS:
            parsed[key] = _coerce_int(row[key], key)
        rows.append(parsed)
    cells = {
        (r["dataset"], r["subject"], r["budget_per_class"],
         r["resample_id"], r["method_code"])
        for r in rows
    }
    dataset = rows[0]["dataset"]
    if len(cells) != 1 or not isinstance(dataset, str) or not dataset.strip():
        raise ValueError(
            "manifest_group must contain exactly one "
            "(dataset, subject, budget, resample, method) cell."
        )
    method = rows[0]["method_code"]
    if method == "A0":
        raise NotImplementedError(
            "A0 (Riemannian alignment) is transductive. Use "
            "augment_cov_alignment_riemannian() with the unlabeled target covariances."
        )
    if method not in ("R0", "E0", "G0", "G1", "G2"):
        raise ValueError(f"unknown method_code in manifest_group: {method}")
    if any(r["status"] != "ok" for r in rows):
        raise ValueError("manifest status must be 'ok' for every row.")
    for key in ("real_seed", "method_seed", "n_synthetic_per_anchor"):
        if rows[0][key] < 0 or any(r[key] != rows[0][key] for r in rows):
            raise ValueError(f"{key} must be non-negative and identical across rows.")
    method_seed = rows[0]["method_seed"]
    recorded_ratio = rows[0]["n_synthetic_per_anchor"]
    if (method == "R0") != (recorded_ratio == 0):
        raise ValueError("n_synthetic_per_anchor must be zero for R0 and positive for augmentation.")
    if ratio_per_anchor is None:
        ratio_per_anchor = recorded_ratio
    elif method != "R0":
        ratio_per_anchor = _coerce_int(ratio_per_anchor, "ratio_per_anchor")
        if ratio_per_anchor < 1:
            raise ValueError("ratio_per_anchor must be a positive integer.")

    source = coerce_cov_stack(source_cov_list, "source_cov_list")
    n_src = source.shape[0]
    labels = coerce_labels(source_labels, n_src, required=True)
    if len({r["class_label"] for r in rows}) != len(rows):
        raise ValueError("manifest cell must contain exactly one row per class.")
    anchor_indices: List[int] = []
    anchor_labels: List[int] = []
    for row in sorted(rows, key=lambda r: r["class_label"]):
        ids = row["real_trial_ids"]
        if not isinstance(ids, (list, tuple, np.ndarray)) or np.ndim(ids) != 1:
            raise ValueError("real_trial_ids must be a sequence of integers.")
        if (len(ids) == 0 or len(ids) != row["n_real_trials"]
                or len(ids) != row["budget_per_class"]):
            raise ValueError("real_trial_ids count must match n_real_trials and budget_per_class.")
        for value in ids:
            tid = _coerce_int(value, "real_trial_ids")
            if not 0 <= tid < n_src:
                raise ValueError(
                    f"manifest real_trial_ids reference index {tid} "
                    f"outside source range [0, {n_src})."
                )
            anchor_indices.append(tid)
            anchor_labels.append(row["class_label"])
    if len(set(anchor_indices)) != len(anchor_indices):
        raise ValueError("manifest real_trial_ids must be distinct.")
    if any(_coerce_int(labels[i], "source_labels") != cls
           for i, cls in zip(anchor_indices, anchor_labels)):
        raise ValueError("source_labels do not match class_label for the recorded real_trial_ids.")
    anchors = source[anchor_indices]
    anchor_labels_arr = np.asarray(anchor_labels, dtype=np.int64)

    if method == "R0":
        return {
            "cov": np.empty((0, source.shape[1], source.shape[2]), dtype=float),
            "anchor": np.empty(0, dtype=np.int64),
            "replicate": np.empty(0, dtype=np.int64),
            "labels": np.empty(0, dtype=anchor_labels_arr.dtype),
            "anchors_used": anchors,
            "params": {"method": "R0", "method_seed": method_seed},
        }
    if method == "G0":
        res = augmentation.augment_cov_riemannian(
            anchors,
            n_aug=ratio_per_anchor,
            sigma=g0_sigma,
            labels=anchor_labels_arr,
            seed=method_seed,
        )
    elif method == "E0":
        res = augmentation.augment_cov_amplitude_matched_euclidean(
            anchors,
            n_aug=ratio_per_anchor,
            g0_sigma=g0_sigma,
            labels=anchor_labels_arr,
            seed=method_seed,
        )
    elif method == "G1":
        res = augmentation.augment_cov_empirical_tangent(
            anchors,
            anchor_labels_arr,
            n_aug=ratio_per_anchor,
            sigma=g1_sigma,
            seed=method_seed,
        )
    elif method == "G2":
        res = augmentation.augment_cov_geodesic_mixup(
            anchors,
            anchor_labels_arr,
            n_aug=ratio_per_anchor,
            beta_alpha=g2_beta_alpha,
            seed=method_seed,
        )
    res["params"]["method_seed"] = method_seed
    res["anchors_used"] = anchors
    return res
