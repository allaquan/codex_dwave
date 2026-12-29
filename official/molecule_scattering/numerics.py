"""Full10 coupled-channel scattering with an absorbing short-range boundary.

The numerical propagation and matching conventions follow the source notebook.
Only circular microwave polarization (xi=0) is supported by the block solver.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
import time
from typing import Optional
import warnings

import numpy as np
from scipy import linalg
from scipy.special import spherical_jn, spherical_kn, spherical_yn

# This module vendors the validated propagation and asymptotic-matching
# routines used by the original package.  The public double-microwave API is
# provided by scattering.py; the older high-level routines below remain
# private implementation details and are not imported by __init__.py.


KB_HARTREE_PER_K = 3.166811563455557e-6


@dataclass(frozen=True)
class ScatteringConfig:
    """Numerical and physical settings for one scattering calculation."""

    r_capture: float = 20.0
    r_match: float = 60_000.0
    r_match_check: float = 40_000.0
    L_values: tuple[int, ...] = (0, 2, 4, 6)
    phase_step: float = 0.15
    min_step: float = 0.01
    max_step: float = 4.0
    segment_boundaries: tuple[float, ...] = (
        40.0,
        80.0,
        160.0,
        400.0,
        1_000.0,
        2_000.0,
        5_000.0,
        10_000.0,
        20_000.0,
        40_000.0,
        60_000.0,
    )
    open_tolerance: float = 1.0e-15
    entrance_overlap_tolerance: float = 0.99
    linear_solve_rcond: float = 1.0e-12
    run_lossless_check: bool = True
    match_at_check_radius: bool = True
    progress: bool = True


@dataclass
class SectorResult:
    total_projection: int
    primitive_indices: np.ndarray
    channels: list[dict]
    open_channel_indices: np.ndarray
    S: np.ndarray
    match_check_S: Optional[np.ndarray]
    diagnostics: dict = field(default_factory=dict)


@dataclass
class ScatteringResult:
    parameters: Parameters
    config: ScatteringConfig
    collision_energy_hartree: float
    total_energy_hartree: float
    entrance_threshold_hartree: float
    entrance_wave_number: float
    channels: list[dict]
    S: np.ndarray
    T: np.ndarray
    K: np.ndarray
    cross_section_matrix: np.ndarray
    loss_probability: np.ndarray
    loss_cross_section: np.ndarray
    a0: complex
    d_m_values: np.ndarray
    S_d: np.ndarray
    K_d_effective: np.ndarray
    A_d_dipolar: np.ndarray
    A_d_wigner: np.ndarray
    sector_results: list[SectorResult]
    diagnostics: dict = field(default_factory=dict)


def _right_solve(A: np.ndarray, B: np.ndarray, rcond: float) -> tuple[np.ndarray, bool]:
    """Return B @ inv(A), using a least-squares fallback near a pole."""

    try:
        return linalg.solve(A.T, B.T, check_finite=False).T, False
    except linalg.LinAlgError:
        solved = linalg.lstsq(A.T, B.T, cond=rcond, check_finite=False)[0].T
        return solved, True


def scattering_to_reactance(S: np.ndarray, rcond: float = 1.0e-12):
    """Cayley transform for the convention S = exp(2 i delta)."""

    identity = np.eye(S.shape[0], dtype=complex)
    K, used_lstsq = _right_solve(identity + S, 1j * (identity - S), rcond)
    return K, used_lstsq


def reactance_to_scattering(K: np.ndarray, rcond: float = 1.0e-12):
    identity = np.eye(K.shape[0], dtype=complex)
    S, used_lstsq = _right_solve(identity - 1j * K, identity + 1j * K, rcond)
    return S, used_lstsq


def _full10_projection_quantum_numbers() -> np.ndarray:
    # m_A + m_B + N in the FULL10_LABELS ordering used by the notebook.
    # Keeping all entries makes the scattering result a true full10 result,
    # even though three double-excitation channels decouple at xi=0.
    return np.array([0, -2, -1, 0, -4, -3, -2, -2, -1, 0], dtype=int)


def _asymptotic_internal_blocks(H_internal, internal_q, entrance_state):
    blocks = []
    for q in sorted(set(internal_q.tolist())):
        primitive = np.flatnonzero(internal_q == q)
        energies, vectors = np.linalg.eigh(H_internal[np.ix_(primitive, primitive)])
        for branch, energy in enumerate(energies):
            vector = np.zeros(len(internal_q), dtype=complex)
            vector[primitive] = vectors[:, branch]
            overlap = float(abs(np.vdot(vector, entrance_state)) ** 2)
            blocks.append(
                {
                    "q_internal": int(q),
                    "branch": int(branch),
                    "threshold": float(energy),
                    "internal_vector": vector,
                    "entrance_overlap": overlap,
                }
            )
    return blocks


def _build_asymptotic_channels_for_sector(
    total_projection,
    primitive_indices,
    LM_basis,
    n_internal,
    internal_blocks,
    total_energy,
    mu,
    open_tolerance,
):
    n_lm = len(LM_basis)
    index_position = {int(index): pos for pos, index in enumerate(primitive_indices)}
    vectors = []
    metadata = []

    for block in internal_blocks:
        q = block["q_internal"]
        required_m = int(total_projection - q)
        for lm_index, (L, M) in enumerate(LM_basis):
            if M != required_m:
                continue
            total_vector = np.zeros(len(primitive_indices), dtype=complex)
            for internal_index, amplitude in enumerate(block["internal_vector"]):
                if abs(amplitude) == 0.0:
                    continue
                global_index = internal_index * n_lm + lm_index
                position = index_position.get(global_index)
                if position is not None:
                    total_vector[position] = amplitude
            norm = np.linalg.norm(total_vector)
            if norm < 1.0e-13:
                continue
            total_vector /= norm
            delta = total_energy - block["threshold"]
            is_open = bool(delta > open_tolerance)
            wave_number = float(np.sqrt(2.0 * mu * delta)) if is_open else None
            decay_number = float(np.sqrt(2.0 * mu * (-delta))) if not is_open else None
            vectors.append(total_vector)
            metadata.append(
                {
                    "sector_M": int(total_projection),
                    "q_internal": int(q),
                    "internal_branch": int(block["branch"]),
                    "threshold_hartree": float(block["threshold"]),
                    "L": int(L),
                    "mL": int(M),
                    "is_open": is_open,
                    "wave_number": wave_number,
                    "decay_number": decay_number,
                    "entrance_overlap": float(block["entrance_overlap"]),
                }
            )

    if not vectors:
        raise RuntimeError(f"No asymptotic channels found in M={total_projection} sector.")
    U_asymptotic = np.column_stack(vectors)
    unitary_error = np.linalg.norm(
        U_asymptotic.conj().T @ U_asymptotic - np.eye(len(metadata)), ord=np.inf
    )
    if unitary_error > 1.0e-10:
        raise RuntimeError(
            f"Asymptotic transformation in M={total_projection} is not unitary: "
            f"{unitary_error:.3e}"
        )
    return U_asymptotic, metadata


def _sector_matrices(Hmw, Vdd, Vcent, primitive_indices, mu, total_energy):
    ix = np.ix_(primitive_indices, primitive_indices)
    identity = np.eye(len(primitive_indices))
    H0 = Hmw[ix] - total_energy * identity
    V3 = Vdd[ix]
    V2 = Vcent[ix]

    def W(radius):
        return 2.0 * mu * (H0 + V2 / radius**2 + V3 / radius**3)

    return H0, V2, V3, W


def _capture_log_derivative(W, r_capture, boundary="capture"):
    W_capture = W(r_capture)
    eigenvalues, eigenvectors = np.linalg.eigh(W_capture)
    if boundary == "capture":
        y_diagonal = np.empty(len(eigenvalues), dtype=complex)
        locally_open = eigenvalues < 0.0
        y_diagonal[locally_open] = -1j * np.sqrt(-eigenvalues[locally_open])
        y_diagonal[~locally_open] = np.sqrt(eigenvalues[~locally_open])
    elif boundary == "lossless":
        # A real Hermitian log derivative reflects all flux and is sufficient
        # for a stringent unitarity test of propagation and matching.
        locally_open = eigenvalues < 0.0
        y_diagonal = np.zeros(len(eigenvalues), dtype=complex)
        y_diagonal[~locally_open] = np.sqrt(eigenvalues[~locally_open])
    else:
        raise ValueError("boundary must be 'capture' or 'lossless'.")
    Y = (eigenvectors * y_diagonal) @ eigenvectors.conj().T
    return Y, locally_open, eigenvalues


def _constant_W_start(W_midpoint, Y0, step):
    eigenvalues, eigenvectors = np.linalg.eigh(W_midpoint)
    c = np.empty_like(eigenvalues)
    s = np.empty_like(eigenvalues)
    positive = eigenvalues > 1.0e-14
    negative = eigenvalues < -1.0e-14
    near_zero = ~(positive | negative)
    root = np.sqrt(eigenvalues[positive])
    c[positive] = np.cosh(root * step)
    s[positive] = np.sinh(root * step) / root
    root = np.sqrt(-eigenvalues[negative])
    c[negative] = np.cos(root * step)
    s[negative] = np.sin(root * step) / root
    c[near_zero] = 1.0
    s[near_zero] = step
    C = (eigenvectors * c) @ eigenvectors.conj().T
    S = (eigenvectors * s) @ eigenvectors.conj().T
    return C + S @ Y0


def _uniform_numerov_segment(Y_start, r_start, r_end, step, W):
    """Propagate one constant-step segment and return Y at its endpoint."""

    length = float(r_end - r_start)
    n_steps = max(4, int(np.ceil(length / step)))
    h = length / n_steps
    size = Y_start.shape[0]
    identity = np.eye(size, dtype=complex)

    def A(radius):
        return identity - (h * h / 12.0) * W(radius)

    def B(radius):
        return 2.0 * identity + (5.0 * h * h / 6.0) * W(radius)

    Q = {}
    Q[1] = _constant_W_start(W(r_start + 0.5 * h), Y_start, h)
    for n in range(1, n_steps + 2):
        r_n = r_start + n * h
        try:
            q_inverse = linalg.solve(Q[n], identity, check_finite=False)
            rhs = B(r_n) - A(r_n - h) @ q_inverse
            Q[n + 1] = linalg.solve(A(r_n + h), rhs, check_finite=False)
        except linalg.LinAlgError as exc:
            raise RuntimeError(
                f"Renormalized Numerov became singular near R={r_n:.6g} a0."
            ) from exc
        if n > n_steps - 2:
            continue
        Q.pop(n - 1, None)

    q_nm1 = Q[n_steps - 1]
    q_n = Q[n_steps]
    q_np1 = Q[n_steps + 1]
    q_np2 = Q[n_steps + 2]
    inv_q_n = linalg.solve(q_n, identity, check_finite=False)
    f_nm2_over_fn = linalg.solve(q_nm1, identity, check_finite=False) @ inv_q_n
    f_np2_over_fn = q_np2 @ q_np1
    Y_end = (
        -f_np2_over_fn
        + 8.0 * q_np1
        - 8.0 * inv_q_n
        + f_nm2_over_fn
    ) / (12.0 * h)
    # For the real, time-independent xi=0 Hamiltonian used here, the
    # log-derivative matrix is complex symmetric.  Reimposing this exact
    # invariant at segment restarts removes accumulated roundoff drift without
    # changing its physical absorptive (imaginary) part.
    Y_end = 0.5 * (Y_end + Y_end.T)
    return Y_end, n_steps, h


def _make_segments(config, W):
    boundaries = [config.r_capture]
    boundaries.extend(
        boundary
        for boundary in config.segment_boundaries
        if config.r_capture < boundary < config.r_match
    )
    boundaries.append(config.r_match)
    boundaries = sorted(set(float(value) for value in boundaries))
    segments = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        samples = (left, 0.5 * (left + right), right)
        max_wave_number = 0.0
        for radius in samples:
            eigenvalues = np.linalg.eigvalsh(W(radius))
            max_wave_number = max(
                max_wave_number, float(np.sqrt(np.max(np.abs(eigenvalues))))
            )
        proposed = config.phase_step / max(max_wave_number, 1.0e-30)
        step = min(config.max_step, max(config.min_step, proposed))
        segments.append((left, right, step, max_wave_number))
    return segments


def _propagate_to_matches(Y_start, config, W):
    segments = _make_segments(config, W)
    Y = Y_start
    matches = {}
    total_steps = 0
    actual_segments = []
    for left, right, proposed_step, max_wave_number in segments:
        Y, n_steps, actual_step = _uniform_numerov_segment(
            Y, left, right, proposed_step, W
        )
        total_steps += n_steps
        actual_segments.append(
            {
                "left": left,
                "right": right,
                "step": actual_step,
                "steps": n_steps,
                "max_local_wave_number": max_wave_number,
                "phase_product": actual_step * max_wave_number,
            }
        )
        if np.isclose(right, config.r_match_check):
            matches[config.r_match_check] = Y.copy()
        if np.isclose(right, config.r_match):
            matches[config.r_match] = Y.copy()
    return matches, total_steps, actual_segments


def _riccati_open_reference(L, k, radius):
    z = k * radius
    j = spherical_jn(L, z)
    y = spherical_yn(L, z)
    jp = spherical_jn(L, z, derivative=True)
    yp = spherical_yn(L, z, derivative=True)
    j_hat = z * j
    y_hat = z * y
    j_hat_prime = k * (j + z * jp)
    y_hat_prime = k * (y + z * yp)
    normalization = np.sqrt(k)
    incoming = (j_hat - 1j * y_hat) / normalization
    outgoing = (j_hat + 1j * y_hat) / normalization
    incoming_prime = (j_hat_prime - 1j * y_hat_prime) / normalization
    outgoing_prime = (j_hat_prime + 1j * y_hat_prime) / normalization
    return incoming, outgoing, incoming_prime, outgoing_prime


def _closed_log_derivative(L, kappa, radius):
    z = kappa * radius
    if z > 500.0:
        return -kappa
    value = spherical_kn(L, z)
    derivative = spherical_kn(L, z, derivative=True)
    riccati = z * value
    riccati_prime = kappa * (value + z * derivative)
    if riccati == 0.0:
        return -kappa
    return float(riccati_prime / riccati)


def _match_scattering_matrix(Y_primitive, radius, U_asymptotic, channels):
    Y = U_asymptotic.conj().T @ Y_primitive @ U_asymptotic
    size = len(channels)
    open_indices = np.array(
        [index for index, channel in enumerate(channels) if channel["is_open"]],
        dtype=int,
    )
    closed_indices = np.array(
        [index for index, channel in enumerate(channels) if not channel["is_open"]],
        dtype=int,
    )
    H_minus = np.zeros((size, len(open_indices)), dtype=complex)
    H_plus = np.zeros_like(H_minus)
    H_minus_prime = np.zeros_like(H_minus)
    H_plus_prime = np.zeros_like(H_minus)
    for column, index in enumerate(open_indices):
        channel = channels[index]
        values = _riccati_open_reference(
            channel["L"], channel["wave_number"], radius
        )
        H_minus[index, column], H_plus[index, column] = values[:2]
        H_minus_prime[index, column], H_plus_prime[index, column] = values[2:]

    closed = np.zeros((size, len(closed_indices)), dtype=complex)
    closed_prime = np.zeros_like(closed)
    for column, index in enumerate(closed_indices):
        channel = channels[index]
        closed[index, column] = 1.0
        closed_prime[index, column] = _closed_log_derivative(
            channel["L"], channel["decay_number"], radius
        )

    coefficient_open = H_plus_prime - Y @ H_plus
    coefficient_closed = closed_prime - Y @ closed
    coefficient = np.hstack((coefficient_open, coefficient_closed))
    rhs = Y @ H_minus - H_minus_prime
    solution = linalg.solve(coefficient, rhs, check_finite=False)
    S = solution[: len(open_indices), :]
    return S, open_indices


def _solve_sector(
    total_projection,
    primitive_indices,
    Hmw,
    Vdd,
    Vcent,
    mu,
    total_energy,
    LM_basis,
    n_internal,
    internal_blocks,
    config,
    boundary="capture",
):
    _, _, _, W = _sector_matrices(
        Hmw, Vdd, Vcent, primitive_indices, mu, total_energy
    )
    U_asymptotic, channels = _build_asymptotic_channels_for_sector(
        total_projection,
        primitive_indices,
        LM_basis,
        n_internal,
        internal_blocks,
        total_energy,
        mu,
        config.open_tolerance,
    )
    Y0, locally_open, local_eigenvalues = _capture_log_derivative(
        W, config.r_capture, boundary=boundary
    )
    matches, total_steps, segments = _propagate_to_matches(Y0, config, W)
    S, open_indices = _match_scattering_matrix(
        matches[config.r_match], config.r_match, U_asymptotic, channels
    )
    check_S = None
    if config.match_at_check_radius and config.r_match_check in matches:
        check_S, check_open = _match_scattering_matrix(
            matches[config.r_match_check],
            config.r_match_check,
            U_asymptotic,
            channels,
        )
        if not np.array_equal(open_indices, check_open):
            raise RuntimeError("Open-channel ordering changed between match radii.")

    open_channels = [channels[index].copy() for index in open_indices]
    diagnostics = {
        "dimension": len(primitive_indices),
        "open_dimension": len(open_indices),
        "locally_open_at_capture": int(np.count_nonzero(locally_open)),
        "local_eigenvalue_min": float(np.min(local_eigenvalues)),
        "local_eigenvalue_max": float(np.max(local_eigenvalues)),
        "total_steps": int(total_steps),
        "segments": segments,
        "boundary": boundary,
    }
    return SectorResult(
        total_projection=int(total_projection),
        primitive_indices=primitive_indices,
        channels=open_channels,
        open_channel_indices=open_indices,
        S=S,
        match_check_S=check_S,
        diagnostics=diagnostics,
    )


def _block_diagonal(blocks):
    if not blocks:
        return np.empty((0, 0), dtype=complex)
    return linalg.block_diag(*blocks)


def _observable_summary(S, channels, config, entrance_wave_number):
    identity = np.eye(S.shape[0], dtype=complex)
    T = identity - S
    K, K_lstsq = scattering_to_reactance(S, config.linear_solve_rcond)
    incoming_k = np.array([channel["wave_number"] for channel in channels])
    prefactor = 2.0 * np.pi / incoming_k**2
    cross_section = np.abs(T) ** 2 * prefactor[np.newaxis, :]
    defect = identity - S.conj().T @ S
    loss_probability = np.real(np.diag(defect))
    loss_cross_section = prefactor * loss_probability

    entrance_indices = [
        index
        for index, channel in enumerate(channels)
        if channel["entrance_overlap"] >= config.entrance_overlap_tolerance
    ]
    s_candidates = [
        index
        for index in entrance_indices
        if channels[index]["L"] == 0 and channels[index]["mL"] == 0
    ]
    if len(s_candidates) != 1:
        raise RuntimeError(f"Expected one entrance s wave, found {len(s_candidates)}.")
    s_index = s_candidates[0]
    s_element = S[s_index, s_index]
    a0 = (1.0 - s_element) / (
        1j * entrance_wave_number * (1.0 + s_element)
    )

    d_candidates = [
        index for index in entrance_indices if channels[index]["L"] == 2
    ]
    d_candidates.sort(key=lambda index: channels[index]["mL"])
    d_m_values = np.array([channels[index]["mL"] for index in d_candidates])
    if not np.array_equal(d_m_values, np.arange(-2, 3)):
        raise RuntimeError(f"Unexpected d-wave mL ordering: {d_m_values}.")
    S_d = S[np.ix_(d_candidates, d_candidates)]
    K_d, Kd_lstsq = scattering_to_reactance(S_d, config.linear_solve_rcond)
    A_d_dipolar = -K_d / entrance_wave_number
    A_d_wigner = -K_d / entrance_wave_number**5

    S_roundtrip, S_lstsq = reactance_to_scattering(K, config.linear_solve_rcond)
    defect_hermitian = 0.5 * (defect + defect.conj().T)
    diagnostics = {
        "s_entrance_global_index": int(s_index),
        "d_entrance_global_indices": [int(value) for value in d_candidates],
        "K_condition_number": float(np.linalg.cond(identity + S)),
        "K_used_lstsq": bool(K_lstsq),
        "Kd_used_lstsq": bool(Kd_lstsq),
        "S_roundtrip_used_lstsq": bool(S_lstsq),
        "S_K_roundtrip_error": float(np.linalg.norm(S_roundtrip - S, ord=np.inf)),
        "minimum_loss_defect_eigenvalue": float(
            np.min(np.linalg.eigvalsh(defect_hermitian))
        ),
        "maximum_loss_probability": float(np.max(loss_probability)),
        "minimum_loss_probability": float(np.min(loss_probability)),
        "minimum_cross_section": float(np.min(cross_section)),
        "d_off_diagonal_max": float(
            np.max(np.abs(S_d - np.diag(np.diag(S_d))))
        ),
    }
    return {
        "T": T,
        "K": K,
        "cross_section": cross_section,
        "loss_probability": loss_probability,
        "loss_cross_section": loss_cross_section,
        "a0": a0,
        "d_m_values": d_m_values,
        "S_d": S_d,
        "K_d": K_d,
        "A_d_dipolar": A_d_dipolar,
        "A_d_wigner": A_d_wigner,
        "diagnostics": diagnostics,
    }


def run_scattering(model: Hamiltonian, config=None):
    """Calculate open-channel S and observables for a prepared model.

    ``temperature_nK`` in model.parameters sets E_coll/k_B for one collision
    energy. This is not a thermal average. Scattering requires xi_deg=0.
    """

    if config is None:
        config = ScatteringConfig()
    if not np.isclose(np.sin(model.parameters.xi), 0.0, atol=1.0e-13):
        raise NotImplementedError(
            "The symmetry-blocked scattering solver requires xi_deg=0."
        )
    if tuple(config.L_values) != model.L_values:
        raise ValueError("config.L_values must match the model; rebuild the Hamiltonian")
    H_internal = model.H_internal
    n_internal = len(model.internal_labels)
    LM_basis = model.LM_basis
    Hmw, Vdd, Vcent = model.Hmw, model.Vdd, model.Vcent
    entrance_threshold = model.entrance_threshold
    entrance_branch = model.entrance_branch
    entrance_overlaps = model.entrance_overlaps
    entrance_state = model.entrance_state

    collision_energy = (
        model.parameters.temperature_nK * 1.0e-9 * KB_HARTREE_PER_K
    )
    total_energy = float(entrance_threshold + collision_energy)
    entrance_wave_number = float(
        np.sqrt(2.0 * model.mu * collision_energy)
    )
    internal_q = _full10_projection_quantum_numbers()
    internal_blocks = _asymptotic_internal_blocks(
        H_internal, internal_q, entrance_state
    )

    total_M_by_primitive = np.array(
        [
            internal_q[internal_index] + M
            for internal_index in range(n_internal)
            for L, M in LM_basis
        ],
        dtype=int,
    )
    projections = range(
        int(np.min(total_M_by_primitive)), int(np.max(total_M_by_primitive)) + 1
    )

    # Direct verification that the exact circular Hamiltonian is block diagonal.
    representative = Hmw + Vdd / 1_000.0**3 + Vcent / 1_000.0**2
    leakage_mask = total_M_by_primitive[:, None] != total_M_by_primitive[None, :]
    symmetry_leakage = float(np.max(np.abs(representative[leakage_mask])))
    hermiticity_error = float(
        np.linalg.norm(representative - representative.conj().T, ord=np.inf)
    )
    if symmetry_leakage > 1.0e-12:
        raise RuntimeError(f"Generalized-M symmetry leakage is {symmetry_leakage:.3e}.")

    sector_results = []
    start_time = time.perf_counter()
    for sector_number, total_projection in enumerate(projections, 1):
        primitive_indices = np.flatnonzero(total_M_by_primitive == total_projection)
        if config.progress:
            print(
                f"capture sector {sector_number:2d}: M={total_projection:+d}, "
                f"dimension={len(primitive_indices)}",
                flush=True,
            )
        sector_results.append(
            _solve_sector(
                total_projection,
                primitive_indices,
                Hmw,
                Vdd,
                Vcent,
                model.mu,
                total_energy,
                LM_basis,
                n_internal,
                internal_blocks,
                config,
                boundary="capture",
            )
        )

    S = _block_diagonal([sector.S for sector in sector_results])
    channels = []
    for sector in sector_results:
        channels.extend(sector.channels)
    observables = _observable_summary(
        S, channels, config, entrance_wave_number
    )

    match_check_blocks = [sector.match_check_S for sector in sector_results]
    if all(block is not None for block in match_check_blocks):
        S_check = _block_diagonal(match_check_blocks)
        match_radius_error = float(
            np.linalg.norm(S - S_check, ord=np.inf)
            / max(np.linalg.norm(S, ord=np.inf), 1.0e-30)
        )
        check_observables = _observable_summary(
            S_check, channels, config, entrance_wave_number
        )
        requested_relative_errors = {
            "a0": float(
                abs(check_observables["a0"] - observables["a0"])
                / max(abs(observables["a0"]), 1.0e-30)
            ),
            "A_d_dipolar": float(
                np.linalg.norm(
                    check_observables["A_d_dipolar"]
                    - observables["A_d_dipolar"],
                    ord=np.inf,
                )
                / max(
                    np.linalg.norm(observables["A_d_dipolar"], ord=np.inf),
                    1.0e-30,
                )
            ),
        }
        match_requested_error = max(requested_relative_errors.values())
    else:
        match_radius_error = None
        requested_relative_errors = None
        match_requested_error = None

    lossless_unitarity_error = None
    if config.run_lossless_check:
        # M=0 contains the s-wave entrance and several coupled outgoing waves.
        total_projection = 0
        primitive_indices = np.flatnonzero(total_M_by_primitive == total_projection)
        if config.progress:
            print("lossless verification sector: M=+0", flush=True)
        lossless = _solve_sector(
            total_projection,
            primitive_indices,
            Hmw,
            Vdd,
            Vcent,
            model.mu,
            total_energy,
            LM_basis,
            n_internal,
            internal_blocks,
            config,
            boundary="lossless",
        )
        lossless_identity = np.eye(lossless.S.shape[0])
        lossless_unitarity_error = float(
            np.linalg.norm(
                lossless.S.conj().T @ lossless.S - lossless_identity, ord=np.inf
            )
        )

    elapsed = time.perf_counter() - start_time
    diagnostics = {
        "basis_mode": "full10",
        "basis_dimension": int(Hmw.shape[0]),
        "number_of_sectors": len(sector_results),
        "open_dimension": int(S.shape[0]),
        "entrance_internal_branch": int(entrance_branch),
        "entrance_internal_overlap": float(entrance_overlaps[entrance_branch]),
        "symmetry_leakage": symmetry_leakage,
        "hamiltonian_hermiticity_error": hermiticity_error,
        "match_radius_relative_S_error": match_radius_error,
        "match_radius_requested_relative_errors": requested_relative_errors,
        "match_radius_requested_max_relative_error": match_requested_error,
        "lossless_M0_unitarity_error": lossless_unitarity_error,
        "elapsed_seconds": float(elapsed),
    }
    diagnostics.update(observables["diagnostics"])

    if diagnostics["minimum_loss_defect_eigenvalue"] < -1.0e-7:
        warnings.warn(
            "The capture S matrix is not subunitary within tolerance; refine "
            "the radial grid before using the observables.",
            RuntimeWarning,
        )
    if lossless_unitarity_error is not None and lossless_unitarity_error > 1.0e-6:
        warnings.warn(
            "The lossless verification is not unitary within 1e-6; refine the "
            "radial grid before using the observables.",
            RuntimeWarning,
        )

    return ScatteringResult(
        parameters=model.parameters,
        config=config,
        collision_energy_hartree=collision_energy,
        total_energy_hartree=total_energy,
        entrance_threshold_hartree=float(entrance_threshold),
        entrance_wave_number=entrance_wave_number,
        channels=channels,
        S=S,
        T=observables["T"],
        K=observables["K"],
        cross_section_matrix=observables["cross_section"],
        loss_probability=observables["loss_probability"],
        loss_cross_section=observables["loss_cross_section"],
        a0=observables["a0"],
        d_m_values=observables["d_m_values"],
        S_d=observables["S_d"],
        K_d_effective=observables["K_d"],
        A_d_dipolar=observables["A_d_dipolar"],
        A_d_wigner=observables["A_d_wigner"],
        sector_results=sector_results,
        diagnostics=diagnostics,
    )


def save_scattering_result(result, output_path):
    """Save numerical arrays and JSON channel metadata without object pickles."""

    output_path = Path(output_path)
    channel_json = json.dumps(result.channels, indent=2, sort_keys=True)
    diagnostic_json = json.dumps(result.diagnostics, indent=2, sort_keys=True)
    config_json = json.dumps(asdict(result.config), indent=2, sort_keys=True)
    parameters_json = json.dumps(asdict(result.parameters), indent=2, sort_keys=True)
    np.savez_compressed(
        output_path,
        S=result.S,
        T=result.T,
        K=result.K,
        cross_section_matrix=result.cross_section_matrix,
        loss_probability=result.loss_probability,
        loss_cross_section=result.loss_cross_section,
        a0=np.asarray(result.a0),
        d_m_values=result.d_m_values,
        S_d=result.S_d,
        K_d_effective=result.K_d_effective,
        A_d_dipolar=result.A_d_dipolar,
        A_d_wigner=result.A_d_wigner,
        collision_energy_hartree=np.asarray(result.collision_energy_hartree),
        total_energy_hartree=np.asarray(result.total_energy_hartree),
        entrance_threshold_hartree=np.asarray(result.entrance_threshold_hartree),
        entrance_wave_number=np.asarray(result.entrance_wave_number),
        channels_json=np.asarray(channel_json),
        diagnostics_json=np.asarray(diagnostic_json),
        config_json=np.asarray(config_json),
        parameters_json=np.asarray(parameters_json),
    )
    return output_path


def run_validation_suite(model, reference_result, progress=True):
    """Run the bounded step-size and capture-radius sensitivity checks.

    The validation runs retain full10.  They omit the already-completed
    lossless and 40k/60k checks so that the additional runtime stays bounded.
    """

    base = reference_result.config
    refined_config = replace(
        base,
        phase_step=0.5 * base.phase_step,
        run_lossless_check=False,
        match_at_check_radius=False,
        progress=progress,
    )
    capture40_config = replace(
        base,
        r_capture=40.0,
        run_lossless_check=False,
        match_at_check_radius=False,
        progress=progress,
    )
    if progress:
        print("\nValidation 1/2: half phase step (full10)", flush=True)
    refined = run_scattering(model, refined_config)
    if progress:
        print("\nValidation 2/2: R_capture=40 a0 (full10)", flush=True)
    capture40 = run_scattering(model, capture40_config)

    def relative_scalar(test, reference):
        return float(abs(test - reference) / max(abs(reference), 1.0e-30))

    def relative_matrix(test, reference):
        return float(
            np.linalg.norm(test - reference, ord=np.inf)
            / max(np.linalg.norm(reference, ord=np.inf), 1.0e-30)
        )

    validation = {
        "step_refinement": {
            "phase_step": refined_config.phase_step,
            "a0_relative_error": relative_scalar(refined.a0, reference_result.a0),
            "A_d_dipolar_relative_error": relative_matrix(
                refined.A_d_dipolar, reference_result.A_d_dipolar
            ),
            "a0_refined": [float(refined.a0.real), float(refined.a0.imag)],
            "A_d_dipolar_diagonal_refined": [
                [float(value.real), float(value.imag)]
                for value in np.diag(refined.A_d_dipolar)
            ],
            "elapsed_seconds": refined.diagnostics["elapsed_seconds"],
        },
        "capture_radius_sensitivity": {
            "r_capture": capture40_config.r_capture,
            "a0_relative_change": relative_scalar(
                capture40.a0, reference_result.a0
            ),
            "A_d_dipolar_relative_change": relative_matrix(
                capture40.A_d_dipolar, reference_result.A_d_dipolar
            ),
            "a0_at_40a0": [float(capture40.a0.real), float(capture40.a0.imag)],
            "A_d_dipolar_diagonal_at_40a0": [
                [float(value.real), float(value.imag)]
                for value in np.diag(capture40.A_d_dipolar)
            ],
            "elapsed_seconds": capture40.diagnostics["elapsed_seconds"],
        },
    }
    validation["step_refinement"]["passes_2_percent"] = bool(
        max(
            validation["step_refinement"]["a0_relative_error"],
            validation["step_refinement"]["A_d_dipolar_relative_error"],
        )
        <= 0.02
    )
    validation["capture_radius_sensitivity"]["within_5_percent"] = bool(
        max(
            validation["capture_radius_sensitivity"]["a0_relative_change"],
            validation["capture_radius_sensitivity"][
                "A_d_dipolar_relative_change"
            ],
        )
        <= 0.05
    )
    reference_result.diagnostics["validation_suite"] = validation
    return validation


def print_scattering_summary(result):
    """Compact notebook-friendly report of the requested observables."""

    print(f"open-channel S/K dimension: {result.S.shape}")
    print(f"entrance k: {result.entrance_wave_number:.9e} a0^-1")
    print(f"a0(100 nK): {result.a0.real:.9e} {result.a0.imag:+.9e}j a0")
    print("\nd-wave mL order:", result.d_m_values.tolist())
    print("A_d^dip diagonal [a0]:")
    print(np.diag(result.A_d_dipolar))
    print("\nA_d^Wigner diagonal [a0^5]:")
    print(np.diag(result.A_d_wigner))
    print("\nDiagnostics:")
    for key in (
        "symmetry_leakage",
        "hamiltonian_hermiticity_error",
        "S_K_roundtrip_error",
        "minimum_loss_defect_eigenvalue",
        "lossless_M0_unitarity_error",
        "match_radius_relative_S_error",
        "d_off_diagonal_max",
        "elapsed_seconds",
    ):
        print(f"  {key}: {result.diagnostics.get(key)}")

