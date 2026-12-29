"""Bound states supported by one or more entrance-origin adiabatic curves."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

from .basis import HARTREE_TO_KHZ


@dataclass
class BoundStates:
    radii_bohr: np.ndarray
    energies_hartree: np.ndarray
    wavefunctions: np.ndarray
    r_mean_bohr: np.ndarray
    r_width_bohr: np.ndarray
    tail_probability: np.ndarray

    @property
    def energies_kHz(self):
        return self.energies_hartree * HARTREE_TO_KHZ

    @property
    def bound_mask(self):
        return self.energies_hartree < 0.0


def solve_bound_states(radii_bohr, potential_hartree, mu, *, n_states=12,
                       sigma_kHz=-0.001, tail_fraction=0.15):
    """Solve a one-dimensional sinc-DVR problem on a uniform radial grid."""
    radii = np.asarray(radii_bohr, dtype=float)
    potential = np.asarray(potential_hartree, dtype=float)
    if radii.ndim != 1 or potential.shape != radii.shape or len(radii) < 4:
        raise ValueError("radii and potential must be matching one-dimensional arrays")
    spacing = np.diff(radii)
    dr = float(spacing[0])
    if not np.allclose(spacing, dr, rtol=1e-9, atol=1e-12):
        raise ValueError("sinc DVR requires a uniform radial grid")
    if not 0.0 < tail_fraction < 1.0:
        raise ValueError("tail_fraction must lie between zero and one")
    n = len(radii)
    difference = np.arange(n)[:, None] - np.arange(n)[None, :]
    kinetic = np.empty((n, n), dtype=float)
    np.fill_diagonal(kinetic, np.pi**2/3.0)
    off_diagonal = difference != 0
    kinetic[off_diagonal] = (
        2.0*(-1.0)**difference[off_diagonal]/difference[off_diagonal]**2
    )
    kinetic /= 2.0*mu*dr**2
    hamiltonian = csr_matrix(kinetic) + diags(potential, format="csr")
    sigma_hartree = sigma_kHz/HARTREE_TO_KHZ
    count = min(int(n_states), n-2)
    energies, vectors = eigsh(hamiltonian, k=count, sigma=sigma_hartree, which="LM")
    order = np.argsort(energies)
    energies = energies[order]
    wavefunctions = vectors[:, order]/np.sqrt(dr)
    probability = np.abs(wavefunctions)**2
    norm = np.sum(probability, axis=0)*dr
    mean = np.sum(probability*radii[:, None], axis=0)*dr/norm
    mean2 = np.sum(probability*radii[:, None]**2, axis=0)*dr/norm
    width = np.sqrt(np.maximum(mean2-mean**2, 0.0))
    tail_start = int(np.floor((1.0-tail_fraction)*n))
    tail = np.sum(probability[tail_start:], axis=0)*dr/norm
    return BoundStates(radii, energies, wavefunctions, mean, width, tail)


def solve_spectrum_bound_states(spectrum, mu, **kwargs):
    """Solve every selected entrance-origin curve in an AdiabaticSpectrum."""
    return {
        f"L{L}_m{m:+d}": solve_bound_states(
            spectrum.radii_bohr, potential, mu, **kwargs
        )
        for (L, m), potential in zip(
            spectrum.entrance_labels, spectrum.entrance_potentials_hartree
        )
    }


def save_bound_states(result: BoundStates, path):
    """Save one bound-state calculation without Python object pickles."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, radii_bohr=result.radii_bohr,
        energies_hartree=result.energies_hartree,
        energies_kHz=result.energies_kHz,
        wavefunctions=result.wavefunctions,
        r_mean_bohr=result.r_mean_bohr,
        r_width_bohr=result.r_width_bohr,
        tail_probability=result.tail_probability,
        bound_mask=result.bound_mask,
    )
    return path
