"""Double-microwave Floquet Hamiltonian for coupled radial propagation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .basis import (
    AMU_TO_ME, DEBYE_TO_AU, FULL10_LABELS, FULL10_Q_INTERNAL,
    H10_mw_pair_func, MHZ_TO_HARTREE, SPECIES, Vdd10_LM_func,
    build_LM_basis,
)

PI_PAIRS = (
    (0, 2, np.sqrt(2.0)),
    (1, 5, 1.0),
    (2, 7, np.sqrt(2.0)),
    (3, 8, 1.0),
)


@dataclass(frozen=True)
class Parameters:
    species: str = "NaCs"
    delta_sigma_MHz: float = 4.0
    omega_sigma_MHz: float = 24.2
    delta_pi_MHz: float = 26.0
    omega_pi_MHz: float = 10.2
    collision_energy_nK: float = 14.0
    dipole_debye: Optional[float] = None
    molecule_mass_amu: Optional[float] = None

    def __post_init__(self):
        if self.species not in SPECIES:
            raise ValueError(f"species must be one of {tuple(SPECIES)}")
        if self.collision_energy_nK <= 0:
            raise ValueError("collision_energy_nK must be positive")

    @property
    def delta_sigma(self): return self.delta_sigma_MHz * MHZ_TO_HARTREE
    @property
    def omega_sigma(self): return self.omega_sigma_MHz * MHZ_TO_HARTREE
    @property
    def delta_pi(self): return self.delta_pi_MHz * MHZ_TO_HARTREE
    @property
    def omega_pi(self): return self.omega_pi_MHz * MHZ_TO_HARTREE
    @property
    def beat(self): return self.delta_sigma - self.delta_pi
    @property
    def d0(self):
        value = SPECIES[self.species][0] if self.dipole_debye is None else self.dipole_debye
        return value * DEBYE_TO_AU
    @property
    def mu(self):
        mass = SPECIES[self.species][1] if self.molecule_mass_amu is None else self.molecule_mass_amu
        return 0.5 * mass * AMU_TO_ME


@dataclass(frozen=True)
class BasisState:
    sideband: int
    internal: int
    lm_index: int
    L: int
    mL: int


@dataclass
class SectorMatrices:
    parameters: Parameters
    total_projection: int
    L_values: tuple[int, ...]
    ncut: int
    lm_basis: tuple[tuple[int, int], ...]
    states: tuple[BasisState, ...]
    lookup: dict[tuple[int, int, int], int]
    h0: np.ndarray
    v2: np.ndarray
    v3: np.ndarray

    def radial_matrix(self, radius):
        return self.h0 + self.v2 / radius**2 + self.v3 / radius**3


def single_dressed(parameters: Parameters):
    h = np.diag([0.0, -parameters.delta_sigma, -parameters.delta_pi, -parameters.delta_sigma])
    h[0, 2] = h[2, 0] = parameters.omega_pi / 2
    h[0, 3] = h[3, 0] = parameters.omega_sigma / 2
    values, vectors = np.linalg.eigh(h)
    return float(values[-1]), vectors[:, -1]


def pair_target(single):
    g, _em, e0, ep = single
    return (
        (0, 0, g*g), (0, 3, np.sqrt(2)*g*ep),
        (1, 2, np.sqrt(2)*g*e0), (0, 9, ep*ep),
        (1, 8, np.sqrt(2)*e0*ep), (2, 7, e0*e0),
    )


def build_sector_matrices(parameters: Parameters, total_projection: int,
                          L_values=(0, 2, 4, 6), ncut=3) -> SectorMatrices:
    L_values = tuple(L_values)
    if not L_values or any(L < 0 or L % 2 != L_values[0] % 2 for L in L_values):
        raise ValueError("L_values must be nonnegative and all have the same parity")
    if ncut < 2:
        raise ValueError("ncut must be at least 2 to contain the entrance pair state")
    lm_basis = build_LM_basis(L_values)
    n_lm = len(lm_basis)
    states = []
    for n in range(-ncut, ncut + 1):
        for internal, q in enumerate(FULL10_Q_INTERNAL):
            required_m = total_projection - int(q) - n
            for lm_index, (L, mL) in enumerate(lm_basis):
                if mL == required_m:
                    states.append(BasisState(n, internal, lm_index, L, mL))
    lookup = {(s.sideband, s.internal, s.lm_index): i for i, s in enumerate(states)}
    size = len(states)
    h0 = np.zeros((size, size), dtype=float)
    v2 = np.zeros_like(h0)
    v3 = np.zeros_like(h0)
    sigma_pair = H10_mw_pair_func(
        parameters.omega_sigma, parameters.delta_sigma, 0.0
    ).real
    full_v3 = Vdd10_LM_func(lm_basis, parameters.d0).real
    for a, state in enumerate(states):
        h0[a, a] += state.sideband * parameters.beat
        v2[a, a] = state.L * (state.L + 1) / (2 * parameters.mu)
        for target_internal in range(10):
            b = lookup.get((state.sideband, target_internal, state.lm_index))
            if b is not None:
                h0[a, b] += sigma_pair[state.internal, target_internal]
        for initial, final, factor in PI_PAIRS:
            if state.internal == initial:
                b = lookup.get((state.sideband + 1, final, state.lm_index))
                if b is not None:
                    h0[a, b] += parameters.omega_pi * factor / 2
                    h0[b, a] += parameters.omega_pi * factor / 2
        for b, other in enumerate(states):
            if state.sideband == other.sideband:
                v3[a, b] = full_v3[
                    state.internal*n_lm + state.lm_index,
                    other.internal*n_lm + other.lm_index,
                ]
    return SectorMatrices(parameters, total_projection, L_values, ncut,
                          lm_basis, tuple(states), lookup, h0, v2, v3)


def entrance_target(sector: SectorMatrices, L: int, mL: int):
    """Prepared separated-pair state in one (L,mL) asymptotic block."""
    _, dressed = single_dressed(sector.parameters)
    lm_index = sector.lm_basis.index((L, mL))
    target = np.zeros(len(sector.states), dtype=complex)
    for n, internal, amplitude in pair_target(dressed):
        index = sector.lookup.get((n, internal, lm_index))
        if index is not None:
            target[index] = amplitude
    norm = np.linalg.norm(target)
    return target / norm if norm > 0 else target


def asymptotic_channels(sector: SectorMatrices, total_energy: float,
                        open_tolerance=1e-15):
    """Diagonalize H0 separately for every (L,mL), returning a square basis."""
    vectors, metadata = [], []
    for lm_index, (L, mL) in enumerate(sector.lm_basis):
        primitive = np.array(
            [i for i, state in enumerate(sector.states) if state.lm_index == lm_index], dtype=int
        )
        if not len(primitive):
            continue
        values, local_vectors = np.linalg.eigh(sector.h0[np.ix_(primitive, primitive)])
        target = entrance_target(sector, L, mL)
        for branch, threshold in enumerate(values):
            vector = np.zeros(len(sector.states), dtype=complex)
            vector[primitive] = local_vectors[:, branch]
            overlap = float(abs(np.vdot(vector, target))**2) if np.linalg.norm(target) else 0.0
            delta = total_energy - threshold
            is_open = bool(delta > open_tolerance)
            vectors.append(vector)
            metadata.append({
                "sector_M": sector.total_projection, "L": L, "mL": mL,
                "internal_branch": branch, "threshold_hartree": float(threshold),
                "entrance_overlap": overlap, "is_open": is_open,
                "wave_number": float(np.sqrt(2*sector.parameters.mu*delta)) if is_open else None,
                "decay_number": float(np.sqrt(2*sector.parameters.mu*(-delta))) if not is_open else None,
            })
    U = np.column_stack(vectors)
    error = np.linalg.norm(U.conj().T @ U - np.eye(U.shape[1]), ord=np.inf)
    if U.shape[0] != U.shape[1] or error > 1e-9:
        raise RuntimeError(f"asymptotic basis is not square/unitary: shape={U.shape}, error={error:.3e}")
    return U, metadata

