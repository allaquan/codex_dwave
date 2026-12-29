"""Experiment-facing summaries of a coupled scattering result."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numerics import KB_HARTREE_PER_K
from .model import Parameters

A0_CM = 5.29177210903e-9
ATOMIC_VELOCITY_CM_S = 2.18769126364e8
RATE_AU_TO_CM3_S = A0_CM**2 * ATOMIC_VELOCITY_CM_S


def principal_fifth_root(values):
    values = np.asarray(values, dtype=complex)
    roots = np.abs(values)**0.2*np.exp(0.2j*np.angle(values))
    return complex(roots.item()) if roots.ndim == 0 else roots


@dataclass
class EntranceObservables:
    wave_number_bohr_inverse: float
    relative_velocity_au: float
    s_channel_index: int
    d_channel_indices: np.ndarray
    d_m_values: np.ndarray
    a_s_bohr: complex
    K_s: complex
    K_d_diagonal: np.ndarray
    A_d_dipolar_diagonal_bohr: np.ndarray
    A_d_wigner_diagonal_bohr5: np.ndarray
    A_d_wigner_fifth_roots_bohr: np.ndarray
    elastic_cross_sections_bohr2: np.ndarray
    total_removal_probabilities: np.ndarray
    capture_probabilities: np.ndarray
    floquet_inelastic_probabilities: np.ndarray
    elastic_rates_cm3_s: np.ndarray
    total_removal_rates_cm3_s: np.ndarray


def summarize_entrance_observables(result):
    """Return even-wave s and five d inputs in the order s,-2,-1,0,+1,+2."""
    if result.config.parity != "even":
        raise ValueError("use summarize_odd_entrance_observables for odd parity")
    s = int(result.diagnostics["s_entrance_index"])
    d = np.asarray(result.diagnostics["d_entrance_indices"], dtype=int)
    indices = np.concatenate(([s], d))
    collision_energy = (
        result.parameters.collision_energy_nK*1e-9*KB_HARTREE_PER_K
    )
    k = float(np.sqrt(2.0*result.parameters.mu*collision_energy))
    velocity = k/result.parameters.mu
    elastic = np.sum(result.cross_section_matrix[:, indices], axis=0)
    removal_probability = result.loss_probability[indices]
    removal_cross_section = result.loss_cross_section[indices]
    K_s = result.K[s, s]
    K_d_diagonal = np.diag(result.K_d).copy()
    A_d_dipolar = -K_d_diagonal/k
    A_d_wigner = np.diag(result.A_d_wigner).copy()
    return EntranceObservables(
        k, velocity, s, d, result.d_m_values.copy(), complex(result.a_s),
        complex(K_s), K_d_diagonal, A_d_dipolar, A_d_wigner,
        principal_fifth_root(A_d_wigner), elastic, removal_probability,
        result.capture_probability_at_decoupling[indices],
        result.inelastic_probability_at_decoupling[indices],
        elastic*velocity*RATE_AU_TO_CM3_S,
        removal_cross_section*velocity*RATE_AU_TO_CM3_S,
    )


@dataclass
class OddEntranceObservables:
    wave_number_bohr_inverse: float
    relative_velocity_au: float
    p_channel_indices: np.ndarray
    p_m_values: np.ndarray
    f_channel_indices: np.ndarray
    f_m_values: np.ndarray
    K_p: np.ndarray
    K_f: np.ndarray
    A_p_dipolar: np.ndarray
    A_f_dipolar: np.ndarray
    elastic_cross_sections_bohr2: np.ndarray
    total_removal_probabilities: np.ndarray
    capture_probabilities: np.ndarray
    floquet_inelastic_probabilities: np.ndarray
    elastic_rates_cm3_s: np.ndarray
    total_removal_rates_cm3_s: np.ndarray


def summarize_odd_entrance_observables(result):
    """Return p and f inputs, ordered by increasing m within each wave."""
    if result.config.parity != "odd":
        raise ValueError("odd entrance observables require odd parity")
    p = np.asarray(result.diagnostics["p_entrance_indices"], dtype=int)
    f = np.asarray(result.diagnostics["f_entrance_indices"], dtype=int)
    indices = np.concatenate((p, f))
    collision_energy = result.parameters.collision_energy_nK*1e-9*KB_HARTREE_PER_K
    k = float(np.sqrt(2.0*result.parameters.mu*collision_energy))
    velocity = k/result.parameters.mu
    elastic = np.sum(result.cross_section_matrix[:, indices], axis=0)
    removal_cross_section = result.loss_cross_section[indices]
    return OddEntranceObservables(
        k, velocity, p, result.p_m_values.copy(), f, result.f_m_values.copy(),
        result.K_p.copy(), result.K_f.copy(), -result.K_p/k, -result.K_f/k,
        elastic, result.loss_probability[indices],
        result.capture_probability_at_decoupling[indices],
        result.inelastic_probability_at_decoupling[indices],
        elastic*velocity*RATE_AU_TO_CM3_S,
        removal_cross_section*velocity*RATE_AU_TO_CM3_S,
    )
