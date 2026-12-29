"""Full adiabatic spectra and entrance-origin curve identification."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .model import Parameters, build_sector_matrices, entrance_target, single_dressed


@dataclass
class AdiabaticSpectrum:
    total_projection: int
    radii_bohr: np.ndarray
    energies_hartree: np.ndarray
    entrance_labels: tuple[tuple[int, int], ...]
    entrance_curve_indices: np.ndarray
    entrance_potentials_hartree: np.ndarray
    entrance_outer_overlaps: np.ndarray
    minimum_step_overlaps: np.ndarray


def compute_entrance_spectrum(parameters: Parameters, total_projection: int, *,
                              L_values=(0, 2, 4, 6), ncut=3,
                              radii_bohr=None) -> AdiabaticSpectrum:
    """Track the complete spectrum and identify every curve from the entrance.

    One entrance-origin curve exists for each included (L,mL=M) pair.  All
    eigenvectors are overlap-assigned between neighboring radii, allowing true
    crossings while keeping avoided-crossing character attached to a track.
    """
    if radii_bohr is None:
        radii_bohr = np.geomspace(20.0, 180_020.0, 300)
    radii = np.asarray(radii_bohr, dtype=float)
    sector = build_sector_matrices(parameters, total_projection, L_values, ncut)
    threshold = 2 * single_dressed(parameters)[0]
    outer_values, outer_vectors = np.linalg.eigh(sector.radial_matrix(radii[-1]))
    n = len(outer_values)
    tracked_values = np.empty((n, len(radii)))
    tracked_values[:, -1] = outer_values - threshold
    previous = outer_vectors
    min_overlap = np.ones(n)
    for index in range(len(radii)-2, -1, -1):
        values, vectors = np.linalg.eigh(sector.radial_matrix(radii[index]))
        overlap = np.abs(previous.conj().T @ vectors)**2
        rows, columns = linear_sum_assignment(-overlap)
        assignment = columns[np.argsort(rows)]
        previous = vectors[:, assignment]
        tracked_values[:, index] = values[assignment] - threshold
        min_overlap = np.minimum(min_overlap, overlap[np.arange(n), assignment])

    labels, targets = [], []
    for L in L_values:
        if abs(total_projection) > L:
            continue
        target = entrance_target(sector, L, total_projection)
        if not np.linalg.norm(target):
            continue
        labels.append((L, total_projection))
        targets.append(target)
    # Assign all entrance targets simultaneously.  At a finite outer radius
    # the asymptotically degenerate L manifolds can mix, so independent argmax
    # choices can otherwise select the same adiabat more than once.
    target_matrix = np.column_stack(targets)
    entrance_overlap_matrix = np.abs(target_matrix.conj().T @ outer_vectors)**2
    target_rows, assigned_curves = linear_sum_assignment(-entrance_overlap_matrix)
    ordering = np.argsort(target_rows)
    curve_indices = np.asarray(assigned_curves[ordering], dtype=int)
    outer_overlaps = entrance_overlap_matrix[
        np.arange(len(labels)), curve_indices
    ]
    return AdiabaticSpectrum(
        total_projection, radii, tracked_values, tuple(labels), curve_indices,
        tracked_values[curve_indices], np.asarray(outer_overlaps),
        min_overlap[curve_indices],
    )

