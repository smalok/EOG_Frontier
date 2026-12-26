"""Stratified subject-wise K-fold splitter guaranteeing zero subject leakage."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FoldSplit:
    """Single cross-validation fold containing row indices and subject sets."""

    fold: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    train_subjects: frozenset[str]
    val_subjects: frozenset[str]


def stratified_subject_kfold(
    subject_ids: Sequence[str],
    labels: Sequence[int],
    n_splits: int = 5,
    seed: int = 42,
) -> list[FoldSplit]:
    """Split samples into ``n_splits`` stratified folds grouped by ``subject_id``.

    Every sample belonging to a given subject is placed exclusively in either
    train or validation for any fold, preventing cross-epoch subject leakage.
    """
    if len(subject_ids) != len(labels):
        raise ValueError(
            f"subject_ids length ({len(subject_ids)}) != labels length ({len(labels)})"
        )
    if len(subject_ids) == 0:
        raise ValueError("subject_ids and labels must not be empty")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    subject_label_map: dict[str, int] = {}
    for sid, lbl in zip(subject_ids, labels, strict=True):
        lbl_int = int(lbl)
        if lbl_int not in (0, 1):
            raise ValueError(f"Binary labels must be 0 or 1, got {lbl_int}")
        if sid in subject_label_map and subject_label_map[sid] != lbl_int:
            raise ValueError(f"Conflicting labels for subject_id {sid!r}")
        subject_label_map[sid] = lbl_int

    neg_subjects = [sid for sid, lbl in subject_label_map.items() if lbl == 0]
    pos_subjects = [sid for sid, lbl in subject_label_map.items() if lbl == 1]

    if len(subject_label_map) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} unique subjects for {n_splits} folds, "
            f"got {len(subject_label_map)}"
        )
    if len(neg_subjects) < n_splits or len(pos_subjects) < n_splits:
        raise ValueError(
            f"Each class needs at least {n_splits} unique subjects for stratified "
            f"splitting (neg={len(neg_subjects)}, pos={len(pos_subjects)})"
        )

    rng = np.random.default_rng(seed)
    neg_order = list(rng.permutation(np.array(neg_subjects, dtype=object)))
    pos_order = list(rng.permutation(np.array(pos_subjects, dtype=object)))

    fold_subjects: list[set[str]] = [set() for _ in range(n_splits)]
    for idx, sid in enumerate(neg_order):
        fold_subjects[idx % n_splits].add(str(sid))
    for idx, sid in enumerate(pos_order):
        fold_subjects[idx % n_splits].add(str(sid))

    subject_arr = np.array(subject_ids, dtype=object)
    folds: list[FoldSplit] = []
    for fold_idx in range(n_splits):
        val_subs = frozenset(fold_subjects[fold_idx])
        train_subs = frozenset(set(subject_label_map.keys()) - val_subs)

        val_mask = np.array([str(sid) in val_subs for sid in subject_arr], dtype=bool)
        train_indices = np.flatnonzero(~val_mask)
        val_indices = np.flatnonzero(val_mask)

        folds.append(
            FoldSplit(
                fold=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                train_subjects=train_subs,
                val_subjects=val_subs,
            )
        )
    return folds
