"""Molecular parameters and the symmetric J=0,1 Floquet Hamiltonian.

Atomic units are used internally. The default species constants reproduce the
values in the source notebook; they can be overridden for updated inputs.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
from sympy.physics.wigner import wigner_3j

MHZ_TO_HARTREE = 1.519829846e-10
HARTREE_TO_KHZ = 6.5796839205e12
HARTREE_TO_MHZ = 6.5796839205e9
DEBYE_TO_AU = 0.3934303
AMU_TO_ME = 1822.888486

# Values copied from the source notebook. Mass is the single-molecule mass.
SPECIES = {"NaCs": (4.69, 156.0), "KAg": (8.5, 148.869)}
FULL10_LABELS = (
    "|g;g;N=0>", "sym|g;e_-;N=-1>", "sym|g;e_0;N=-1>",
    "sym|g;e_+;N=-1>", "|e_-;e_-;N=-2>",
    "sym|e_-;e_0;N=-2>", "sym|e_-;e_+;N=-2>",
    "|e_0;e_0;N=-2>", "sym|e_0;e_+;N=-2>",
    "|e_+;e_+;N=-2>",
)
# m_A + m_B + Floquet photon number in FULL10_LABELS order. For xi=0,
# q_internal + m_L is a conserved block label.
FULL10_Q_INTERNAL = np.array([0, -2, -1, 0, -4, -3, -2, -2, -1, 0], dtype=int)
VDD_TERMS_10 = (
    (1, 1, 0, 1 / 3), (1, 2, 1, -1 / np.sqrt(3)),
    (1, 3, 2, np.sqrt(2 / 3)), (2, 1, -1, 1 / np.sqrt(3)),
    (2, 2, 0, -2 / 3), (2, 3, 1, 1 / np.sqrt(3)),
    (3, 1, -2, np.sqrt(2 / 3)), (3, 2, -1, -1 / np.sqrt(3)),
    (3, 3, 0, 1 / 3),
)


@dataclass(frozen=True)
class Parameters:
    species: str = "NaCs"
    delta_MHz: float = 6.0
    omega_MHz: float = 10.5
    xi_deg: float = 0.0
    temperature_nK: float = 100.0  # Collision energy E/k_B, not a thermal average.
    dipole_debye: Optional[float] = None
    molecule_mass_amu: Optional[float] = None

    def __post_init__(self):
        if self.species not in SPECIES:
            raise ValueError(f"species must be one of {tuple(SPECIES)}")
        if self.temperature_nK <= 0:
            raise ValueError("temperature_nK must be positive")
        if self.dipole_debye is not None and self.dipole_debye <= 0:
            raise ValueError("dipole_debye must be positive")
        if self.molecule_mass_amu is not None and self.molecule_mass_amu <= 0:
            raise ValueError("molecule_mass_amu must be positive")

    @property
    def Omega(self):
        return self.omega_MHz * MHZ_TO_HARTREE

    @property
    def Delta(self):
        return self.delta_MHz * MHZ_TO_HARTREE

    @property
    def xi(self):
        return np.deg2rad(self.xi_deg)

    @property
    def d0(self):
        value = SPECIES[self.species][0] if self.dipole_debye is None else self.dipole_debye
        return value * DEBYE_TO_AU

    @property
    def mu(self):
        mass = SPECIES[self.species][1] if self.molecule_mass_amu is None else self.molecule_mass_amu
        return 0.5 * mass * AMU_TO_ME


@dataclass
class Hamiltonian:
    parameters: Parameters
    L_values: tuple[int, ...]
    LM_basis: tuple[tuple[int, int], ...]
    internal_labels: tuple[str, ...]
    H_internal: np.ndarray
    Hmw: np.ndarray
    Vdd: np.ndarray
    Vcent: np.ndarray
    entrance_threshold: float
    entrance_branch: int
    entrance_overlaps: np.ndarray
    entrance_state: np.ndarray

    @property
    def mu(self):
        return self.parameters.mu

    def radial_matrix(self, radius_bohr):
        return self.Hmw + self.Vdd / radius_bohr**3 + self.Vcent / radius_bohr**2


def H10_mw_pair_func(Omega, Delta, xi):
    vp, vm = 0.5 * Omega * np.cos(xi), 0.5 * Omega * np.sin(xi)
    rt2 = np.sqrt(2.0)
    H = np.diag([0.0] + [-Delta] * 3 + [-2 * Delta] * 6).astype(complex)
    couplings = {
        (0, 1): rt2 * vm, (0, 3): rt2 * vp, (1, 4): rt2 * vm,
        (1, 6): vp, (2, 5): vm, (2, 8): vp, (3, 6): vm,
        (3, 9): rt2 * vp,
    }
    for (i, j), value in couplings.items():
        H[i, j] = value
        H[j, i] = np.conjugate(value)
    return H


def build_LM_basis(L_values):
    return tuple((L, M) for L in L_values for M in range(-L, L + 1))


@lru_cache(maxsize=16)
def _angular_matrices(LM_basis):
    matrices = {}
    for q in range(-2, 3):
        matrices[q] = np.array([
            [(-1.0)**M * np.sqrt((2*L+1)*(2*Lp+1))
             * float(wigner_3j(L, 2, Lp, 0, 0, 0))
             * float(wigner_3j(L, 2, Lp, -M, q, Mp))
             for Lp, Mp in LM_basis] for L, M in LM_basis
        ])
    return matrices


def Vdd10_LM_func(LM_basis, d0):
    LM_basis = tuple(LM_basis)
    nLM = len(LM_basis)
    V = np.zeros((10*nLM, 10*nLM), dtype=complex)
    angular = _angular_matrices(LM_basis)
    for i, j, q, coefficient in VDD_TERMS_10:
        V[i*nLM:(i+1)*nLM, j*nLM:(j+1)*nLM] = d0**2 * coefficient * angular[q]
    return V


def Vcent_LM_func(LM_basis, n_internal, mu):
    diagonal = np.array([L*(L+1)/(2*mu) for L, _ in LM_basis])
    return np.diag(np.tile(diagonal, n_internal))


def entrance_channel_offset(Omega, Delta, xi, H_internal, active_internal):
    vp, vm = 0.5 * Omega * np.cos(xi), 0.5 * Omega * np.sin(xi)
    H1 = np.array([[0, vm, 0, vp], [vm, -Delta, 0, 0],
                   [0, 0, -Delta, 0], [vp, 0, 0, -Delta]], dtype=complex)
    eval1, evec1 = np.linalg.eigh(H1)
    ag, am, a0, ap = evec1[:, np.argmax(eval1)]
    target10 = np.array([
        ag*ag, np.sqrt(2)*ag*am, np.sqrt(2)*ag*a0, np.sqrt(2)*ag*ap,
        am*am, np.sqrt(2)*am*a0, np.sqrt(2)*am*ap, a0*a0,
        np.sqrt(2)*a0*ap, ap*ap,
    ], dtype=complex)
    target = target10[active_internal]
    target /= np.linalg.norm(target)
    energies, vectors = np.linalg.eigh(H_internal)
    overlaps = np.abs(vectors.conj().T @ target)**2
    branch = int(np.argmax(overlaps))
    return float(energies[branch]), branch, overlaps, target


def build_hamiltonian(parameters: Parameters, L_values=(0, 2, 4, 6)) -> Hamiltonian:
    """Build full10 Hamiltonian coefficients; energies and lengths are atomic units."""
    L_values = tuple(L_values)
    if not L_values or any(L < 0 or not isinstance(L, int) for L in L_values):
        raise ValueError("L_values must be nonnegative integers")
    LM_basis = build_LM_basis(L_values)
    H_internal = H10_mw_pair_func(parameters.Omega, parameters.Delta, parameters.xi)
    nLM = len(LM_basis)
    Hmw = np.kron(H_internal, np.eye(nLM))
    Vdd = Vdd10_LM_func(LM_basis, parameters.d0)
    Vcent = Vcent_LM_func(LM_basis, 10, parameters.mu)
    threshold, branch, overlaps, entrance = entrance_channel_offset(
        parameters.Omega, parameters.Delta, parameters.xi, H_internal, np.arange(10)
    )
    return Hamiltonian(parameters, L_values, LM_basis, FULL10_LABELS,
                       H_internal, Hmw, Vdd, Vcent, threshold, branch,
                       overlaps, entrance)

