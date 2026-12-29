"""Full coupled-channel capture scattering for the double-microwave model."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Optional

import numpy as np
from scipy import linalg

from .numerics import (
    KB_HARTREE_PER_K, ScatteringConfig as NumerovConfig,
    _capture_log_derivative, _closed_log_derivative,
    _match_scattering_matrix, _propagate_to_matches,
    _riccati_open_reference, _uniform_numerov_segment,
    reactance_to_scattering,
    scattering_to_reactance,
)

from .model import Parameters, asymptotic_channels, build_sector_matrices, single_dressed


@dataclass(frozen=True)
class CoupledConfig:
    """Basis and propagation settings.

    Defaults retain the requested M=-2..2 blocks and the original 20-a0
    absorbing capture boundary.  The match radii are deliberately finite for
    the full matrix propagation; their sensitivity is recorded for every run.
    """
    L_values: tuple[int, ...] = (0, 2, 4, 6)
    ncut: int = 3
    total_projections: tuple[int, ...] = (-2, -1, 0, 1, 2)
    r_capture: float = 20.0
    r_inner_check: float = 40_000.0
    r_decouple: float = 60_000.0
    r_match_check: float = 8_000_000.0
    r_match: float = 16_000_000.0
    phase_step: float = 0.15
    min_step: float = 0.02
    max_step: float = 4.0
    tail_phase_step: float = 0.25
    tail_min_step: float = 20.0
    tail_max_step: float = 20_000.0
    entrance_overlap_tolerance: float = 0.95
    open_tolerance: float = 1e-15
    run_lossless_check: bool = True
    progress: bool = True

    @property
    def parity(self):
        if not self.L_values or any(L < 0 or L % 2 != self.L_values[0] % 2 for L in self.L_values):
            raise ValueError("L_values must be nonnegative and all have the same parity")
        return "odd" if self.L_values[0] % 2 else "even"


@dataclass
class SectorResult:
    M: int
    dimension: int
    channels: list[dict]
    S: np.ndarray
    S_check: np.ndarray
    diagnostics: dict = field(default_factory=dict)


@dataclass
class CoupledResult:
    parameters: Parameters
    config: CoupledConfig
    channels: list[dict]
    S: np.ndarray
    K: np.ndarray
    cross_section_matrix: np.ndarray
    loss_probability: np.ndarray
    loss_cross_section: np.ndarray
    capture_probability_at_decoupling: np.ndarray
    inelastic_probability_at_decoupling: np.ndarray
    a_s: complex
    d_m_values: np.ndarray
    S_d: np.ndarray
    K_d: np.ndarray
    A_d_wigner: np.ndarray
    sector_results: list[SectorResult]
    diagnostics: dict
    p_m_values: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    f_m_values: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    S_p: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=complex))
    K_p: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=complex))
    S_f: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=complex))
    K_f: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=complex))


def _segments(config: CoupledConfig):
    candidates = (
        40.0, 80.0, 160.0, 400.0, 1_000.0, 2_000.0, 5_000.0,
        10_000.0, 20_000.0, 40_000.0, 60_000.0, 80_000.0,
        config.r_inner_check, config.r_decouple,
    )
    return tuple(sorted(set(x for x in candidates if config.r_capture < x <= config.r_decouple)))


def _numerov_config(config: CoupledConfig):
    return NumerovConfig(
        r_capture=config.r_capture, r_match=config.r_decouple,
        r_match_check=config.r_inner_check, L_values=config.L_values,
        phase_step=config.phase_step, min_step=config.min_step,
        max_step=config.max_step, segment_boundaries=_segments(config),
        open_tolerance=config.open_tolerance,
        entrance_overlap_tolerance=config.entrance_overlap_tolerance,
        run_lossless_check=False, match_at_check_radius=True,
        progress=config.progress,
    )


def _solve_sector(parameters, M, total_energy, config, boundary="capture"):
    sector = build_sector_matrices(parameters, M, config.L_values, config.ncut)
    U, all_channels = asymptotic_channels(sector, total_energy, config.open_tolerance)
    identity = np.eye(len(sector.states))

    def W(radius):
        return 2 * parameters.mu * (
            sector.h0 - total_energy*identity
            + sector.v2/radius**2 + sector.v3/radius**3
        )

    Y0, locally_open, capture_eigenvalues = _capture_log_derivative(
        W, config.r_capture, boundary=boundary
    )
    numerical = _numerov_config(config)
    matches, steps, segments = _propagate_to_matches(Y0, numerical, W)
    full_S, full_open_indices = _match_scattering_matrix(
        matches[config.r_decouple], config.r_decouple, U, all_channels
    )
    # Transform the propagated log derivative to asymptotic channels and
    # eliminate every non-entrance channel using outgoing (open) or decaying
    # (closed) boundary conditions.  The remaining optical log derivative
    # carries all capture and inelastic loss into the long-range propagation.
    Y = U.conj().T @ matches[config.r_decouple] @ U
    entrance = np.array([
        i for i, channel in enumerate(all_channels)
        if channel["entrance_overlap"] >= config.entrance_overlap_tolerance
    ], dtype=int)
    eliminated = np.array([i for i in range(len(all_channels)) if i not in set(entrance)], dtype=int)
    if not len(entrance):
        raise RuntimeError(f"no entrance-origin channels found in M={M}")
    Yaa = Y[np.ix_(entrance, entrance)]
    if len(eliminated):
        boundary_logs = np.empty(len(eliminated), dtype=complex)
        for local, index in enumerate(eliminated):
            channel = all_channels[index]
            if channel["is_open"]:
                _, outgoing, _, outgoing_prime = _riccati_open_reference(
                    channel["L"], channel["wave_number"], config.r_decouple
                )
                boundary_logs[local] = outgoing_prime / outgoing
            else:
                boundary_logs[local] = _closed_log_derivative(
                    channel["L"], channel["decay_number"], config.r_decouple
                )
        Yab = Y[np.ix_(entrance, eliminated)]
        Yba = Y[np.ix_(eliminated, entrance)]
        Ybb = Y[np.ix_(eliminated, eliminated)]
        Yaa = Yaa - Yab @ linalg.solve(
            Ybb-np.diag(boundary_logs), Yba, check_finite=False
        )
    entrance_channels = [all_channels[index].copy() for index in entrance]
    if not all(channel["is_open"] for channel in entrance_channels):
        raise RuntimeError("an entrance-origin channel is unexpectedly closed")

    # Algebraic validation of the channel elimination.  Matching the reduced
    # log derivative at this same radius must reproduce the entrance sub-block
    # of the full scattering matrix.
    reduced_S_at_decoupling, reduced_open = _match_scattering_matrix(
        Yaa, config.r_decouple, np.eye(len(entrance), dtype=complex), entrance_channels
    )
    if not np.array_equal(reduced_open, np.arange(len(entrance))):
        raise RuntimeError("unexpected reduced-channel ordering at decoupling")
    open_position = {index: position for position, index in enumerate(full_open_indices)}
    entrance_positions = [open_position[index] for index in entrance]
    expected_entrance_block = full_S[np.ix_(entrance_positions, entrance_positions)]
    reduction_error = float(
        np.linalg.norm(reduced_S_at_decoupling-expected_entrance_block, ord=np.inf)
        / max(np.linalg.norm(expected_entrance_block, ord=np.inf), 1e-30)
    )

    # Flux accounting before the long-range reduced propagation. Capture is
    # the flux missing after summing all open outputs; inelastic transfer is
    # flux into open channels outside the entrance-origin manifold.
    entrance_position_set = set(entrance_positions)
    eliminated_positions = [
        position for position in range(len(full_open_indices))
        if position not in entrance_position_set
    ]
    capture_by_channel = []
    inelastic_by_channel = []
    for position in entrance_positions:
        total_open_flux = float(np.sum(np.abs(full_S[:, position])**2))
        capture_by_channel.append(max(0.0, 1.0-total_open_flux))
        inelastic_by_channel.append(float(
            np.sum(np.abs(full_S[eliminated_positions, position])**2)
        ) if eliminated_positions else 0.0)
    Ue = U[:, entrance]
    h0e = Ue.conj().T @ sector.h0 @ Ue
    v2e = Ue.conj().T @ sector.v2 @ Ue
    v3e = Ue.conj().T @ sector.v3 @ Ue
    eye_e = np.eye(len(entrance), dtype=complex)

    def W_entrance(radius):
        return 2*parameters.mu*(h0e-total_energy*eye_e+v2e/radius**2+v3e/radius**3)

    tail_matches, tail_steps, tail_segments = _propagate_tail(
        Yaa, W_entrance, config
    )
    identity_e = np.eye(len(entrance), dtype=complex)
    S, entrance_open = _match_scattering_matrix(
        tail_matches[config.r_match], config.r_match, identity_e, entrance_channels
    )
    S_check, check_open = _match_scattering_matrix(
        tail_matches[config.r_match_check], config.r_match_check,
        identity_e, entrance_channels
    )
    if not np.array_equal(entrance_open, check_open):
        raise RuntimeError("entrance channel ordering changed between tail matches")
    relative_check = np.linalg.norm(S-S_check, ord=np.inf) / max(np.linalg.norm(S, ord=np.inf), 1e-30)
    full_unitarity = float(np.linalg.norm(
        full_S.conj().T @ full_S-np.eye(full_S.shape[0]), ord=np.inf
    ))
    return SectorResult(M, len(sector.states), entrance_channels, S, S_check, {
        "boundary": boundary, "locally_open_at_capture": int(np.count_nonzero(locally_open)),
        "capture_eigenvalue_min": float(capture_eigenvalues.min()),
        "capture_eigenvalue_max": float(capture_eigenvalues.max()),
        "inner_steps": int(steps), "inner_segments": segments,
        "tail_steps": int(tail_steps), "tail_segments": tail_segments,
        "full_open_dimension_at_decoupling": int(len(full_open_indices)),
        "entrance_dimension": int(len(entrance)),
        "full_S_unitarity_error_at_decoupling": full_unitarity,
        "channel_elimination_relative_error": reduction_error,
        "capture_probability_by_entrance_channel": capture_by_channel,
        "inelastic_probability_by_entrance_channel": inelastic_by_channel,
        "capture_probability_max_at_decoupling": float(max(capture_by_channel, default=0.0)),
        "inelastic_probability_max_at_decoupling": float(max(inelastic_by_channel, default=0.0)),
        "match_radius_relative_S_error": float(relative_check),
    })


def _propagate_tail(Y_start, W, config):
    boundaries = [config.r_decouple]
    boundaries.extend(
        value for value in (
            100_000.0, 200_000.0, 500_000.0, 1_000_000.0,
            2_000_000.0, 4_000_000.0, config.r_match_check,
            12_000_000.0, config.r_match,
        ) if config.r_decouple < value < config.r_match
    )
    boundaries.append(config.r_match)
    boundaries = sorted(set(boundaries))
    Y = Y_start
    matches = {}
    total_steps = 0
    segments = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        max_wave = 0.0
        for radius in (left, 0.5*(left+right), right):
            eigenvalues = np.linalg.eigvalsh(W(radius))
            max_wave = max(max_wave, float(np.sqrt(np.max(np.abs(eigenvalues)))))
        proposed = config.tail_phase_step/max(max_wave, 1e-30)
        step = min(config.tail_max_step, max(config.tail_min_step, proposed))
        Y, count, actual = _uniform_numerov_segment(Y, left, right, step, W)
        total_steps += count
        segments.append({"left": left, "right": right, "step": actual, "steps": count})
        if np.isclose(right, config.r_match_check):
            matches[config.r_match_check] = Y.copy()
        if np.isclose(right, config.r_match):
            matches[config.r_match] = Y.copy()
    return matches, total_steps, segments


def _block_diag(matrices):
    return linalg.block_diag(*matrices) if matrices else np.empty((0, 0), complex)


def _observables(S, channels, parameters, config):
    identity = np.eye(len(channels), dtype=complex)
    K, used_lstsq = scattering_to_reactance(S)
    wave_numbers = np.array([channel["wave_number"] for channel in channels])
    prefactors = 2*np.pi/wave_numbers**2
    cross_sections = np.abs(identity-S)**2 * prefactors[np.newaxis, :]
    defect = identity - S.conj().T @ S
    loss = np.real(np.diag(defect))
    loss_cross_sections = prefactors * loss
    entrance = [i for i,c in enumerate(channels)
                if c["entrance_overlap"] >= config.entrance_overlap_tolerance]
    def wave_block(L):
        indices = sorted((i for i in entrance if channels[i]["L"] == L),
                         key=lambda i: channels[i]["mL"])
        m_values = np.array([channels[i]["mL"] for i in indices], dtype=int)
        if not np.array_equal(m_values, np.arange(-L, L+1)):
            raise RuntimeError(f"expected L={L} entrance m=-{L}..{L}, found {m_values}")
        block_S = S[np.ix_(indices, indices)]
        block_K, lstsq = scattering_to_reactance(block_S)
        return indices, m_values, block_S, block_K, bool(lstsq)

    common = dict(K=K, cross_sections=cross_sections, loss=loss,
                  loss_cross_sections=loss_cross_sections)
    diagnostics = {
        "parity": config.parity, "K_used_lstsq": bool(used_lstsq),
        "minimum_loss_probability": float(loss.min()),
        "maximum_loss_probability": float(loss.max()),
        "minimum_loss_defect_eigenvalue": float(np.linalg.eigvalsh(0.5*(defect+defect.conj().T)).min()),
    }
    if config.parity == "even":
        s_indices = [i for i in entrance if channels[i]["L"] == 0 and channels[i]["mL"] == 0]
        if len(s_indices) != 1:
            raise RuntimeError(f"expected one entrance s channel, found {len(s_indices)}")
        s_index = s_indices[0]
        k = wave_numbers[s_index]
        s_element = S[s_index, s_index]
        d_indices, d_m, S_d, K_d, kd_lstsq = wave_block(2)
        diagnostics.update(s_entrance_index=s_index, d_entrance_indices=d_indices,
                           Kd_used_lstsq=kd_lstsq)
        return dict(**common, a_s=(1-s_element)/(1j*k*(1+s_element)),
                    d_indices=d_indices, d_m=d_m, S_d=S_d, K_d=K_d,
                    A_d_wigner=-K_d/k**5, diagnostics=diagnostics)
    p_indices, p_m, S_p, K_p, kp_lstsq = wave_block(1)
    f_indices, f_m, S_f, K_f, kf_lstsq = wave_block(3)
    diagnostics.update(p_entrance_indices=p_indices, f_entrance_indices=f_indices,
                       Kp_used_lstsq=kp_lstsq, Kf_used_lstsq=kf_lstsq)
    return dict(**common, p_indices=p_indices, p_m=p_m, S_p=S_p, K_p=K_p,
                f_indices=f_indices, f_m=f_m, S_f=S_f, K_f=K_f,
                diagnostics=diagnostics)


def run_coupled_scattering(parameters: Parameters, config: Optional[CoupledConfig] = None):
    config = CoupledConfig() if config is None else config
    parity = config.parity
    required_M = 2 if parity == "even" else 3
    if not set(range(-required_M, required_M+1)).issubset(config.total_projections):
        raise ValueError(f"{parity} mode requires M=-{required_M}..{required_M} to include all d/f entrances")
    if (2 if parity == "even" else 3) not in config.L_values:
        raise ValueError(f"{parity} mode requires L={required_M}")
    threshold = 2*single_dressed(parameters)[0]
    collision_energy = parameters.collision_energy_nK*1e-9*KB_HARTREE_PER_K
    total_energy = threshold + collision_energy
    start = time.perf_counter()
    sectors = []
    for M in config.total_projections:
        if config.progress:
            print(f"capture propagation M={M:+d}", flush=True)
        sectors.append(_solve_sector(parameters, M, total_energy, config, "capture"))
    S = _block_diag([sector.S for sector in sectors])
    S_check = _block_diag([sector.S_check for sector in sectors])
    channels = [channel for sector in sectors for channel in sector.channels]
    obs = _observables(S, channels, parameters, config)
    obs_check = _observables(S_check, channels, parameters, config)
    matched_blocks = ("K_d",) if parity == "even" else ("K_p", "K_f")
    block_match_errors = {
        key: float(np.linalg.norm(obs[key]-obs_check[key], ord=np.inf)
                   / max(np.linalg.norm(obs[key], ord=np.inf), 1e-30))
        for key in matched_blocks
    }
    entrance_indices = (
        [obs["diagnostics"]["s_entrance_index"], *obs["d_indices"]]
        if parity == "even" else [*obs["p_indices"], *obs["f_indices"]]
    )
    entrance_loss_match_error = float(
        np.max(np.abs(obs["loss"][entrance_indices]-obs_check["loss"][entrance_indices]))
    )
    lossless_error = None
    if config.run_lossless_check:
        if config.progress:
            print("lossless verification M=+0", flush=True)
        lossless = _solve_sector(parameters, 0, total_energy, config, "lossless")
        lossless_error = lossless.diagnostics["full_S_unitarity_error_at_decoupling"]
    diagnostics = {
        "basis": "double_microwave_full_floquet_coupled",
        "sector_dimensions": {str(s.M): s.dimension for s in sectors},
        "open_dimension": len(channels),
        "r_capture_bohr": config.r_capture,
        "match_radius_relative_S_error": float(
            np.linalg.norm(S-S_check, ord=np.inf)/max(np.linalg.norm(S, ord=np.inf),1e-30)
        ),
        **({"match_radius_relative_a_s_error": float(
            abs(obs["a_s"]-obs_check["a_s"])/max(abs(obs["a_s"]),1e-30)
        ), "match_radius_relative_K_d_error": block_match_errors["K_d"]}
           if parity == "even" else {
               "match_radius_relative_K_p_error": block_match_errors["K_p"],
               "match_radius_relative_K_f_error": block_match_errors["K_f"]}),
        "match_radius_max_absolute_entrance_loss_error": entrance_loss_match_error,
        "lossless_M0_unitarity_error": lossless_error,
        "elapsed_seconds": time.perf_counter()-start,
        **obs["diagnostics"],
    }
    capture_probability = np.concatenate([
        np.asarray(sector.diagnostics["capture_probability_by_entrance_channel"])
        for sector in sectors
    ])
    inelastic_probability = np.concatenate([
        np.asarray(sector.diagnostics["inelastic_probability_by_entrance_channel"])
        for sector in sectors
    ])
    diagnostics["maximum_channel_elimination_relative_error"] = float(max(
        sector.diagnostics["channel_elimination_relative_error"] for sector in sectors
    ))
    diagnostics["maximum_capture_probability_at_decoupling"] = float(capture_probability.max())
    diagnostics["maximum_inelastic_probability_at_decoupling"] = float(inelastic_probability.max())
    result = CoupledResult(
        parameters, config, channels, S, obs["K"], obs["cross_sections"],
        obs["loss"], obs["loss_cross_sections"], capture_probability,
        inelastic_probability,
        obs["a_s"] if parity == "even" else complex(np.nan),
        obs["d_m"] if parity == "even" else np.array([], dtype=int),
        obs["S_d"] if parity == "even" else np.empty((0, 0), dtype=complex),
        obs["K_d"] if parity == "even" else np.empty((0, 0), dtype=complex),
        obs["A_d_wigner"] if parity == "even" else np.empty((0, 0), dtype=complex),
        sectors, diagnostics,
    )
    if parity == "odd":
        result.p_m_values, result.f_m_values = obs["p_m"], obs["f_m"]
        result.S_p, result.K_p = obs["S_p"], obs["K_p"]
        result.S_f, result.K_f = obs["S_f"], obs["K_f"]
    return result


def save_result(result: CoupledResult, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    threshold = 2*single_dressed(result.parameters)[0]
    collision_energy = (
        result.parameters.collision_energy_nK*1e-9*KB_HARTREE_PER_K
    )
    total_energy = threshold + collision_energy
    entrance_wave_number = np.sqrt(2*result.parameters.mu*collision_energy)
    T = np.eye(len(result.S), dtype=complex)-result.S
    S_match_check = _block_diag([sector.S_check for sector in result.sector_results])
    sector_diagnostics = {
        str(sector.M): sector.diagnostics for sector in result.sector_results
    }
    units = {
        "energies": "hartree", "lengths": "bohr", "wave_number": "bohr^-1",
        "cross_sections": "bohr^2", "microwave_parameters": "MHz",
        "collision_energy": "nK (E/kB; not thermally averaged)",
    }
    payload = dict(
        format_version=np.asarray(1), parity=np.asarray(result.config.parity), S=result.S,
        S_match_check=S_match_check, T=T, K=result.K,
        cross_section_matrix=result.cross_section_matrix,
        loss_probability=result.loss_probability,
        loss_cross_section=result.loss_cross_section,
        capture_probability_at_decoupling=result.capture_probability_at_decoupling,
        inelastic_probability_at_decoupling=result.inelastic_probability_at_decoupling,
        collision_energy_hartree=np.asarray(collision_energy),
        total_energy_hartree=np.asarray(total_energy),
        entrance_threshold_hartree=np.asarray(threshold),
        entrance_wave_number_bohr_inverse=np.asarray(entrance_wave_number),
        channels_json=np.asarray(json.dumps(result.channels, indent=2)),
        parameters_json=np.asarray(json.dumps(asdict(result.parameters), indent=2)),
        config_json=np.asarray(json.dumps(asdict(result.config), indent=2)),
        diagnostics_json=np.asarray(json.dumps(result.diagnostics, indent=2)),
        sector_diagnostics_json=np.asarray(json.dumps(sector_diagnostics, indent=2)),
    )
    if result.config.parity == "even":
        units.update(A_d_dipolar="bohr", A_d_wigner="bohr^5")
        payload.update(a_s=np.asarray(result.a_s), d_m_values=result.d_m_values,
                       S_d=result.S_d, K_d=result.K_d,
                       A_d_dipolar=-result.K_d/entrance_wave_number,
                       A_d_wigner=result.A_d_wigner)
    else:
        units.update(A_p_dipolar="bohr", A_f_dipolar="bohr")
        payload.update(p_m_values=result.p_m_values, f_m_values=result.f_m_values,
                       S_p=result.S_p, K_p=result.K_p,
                       S_f=result.S_f, K_f=result.K_f,
                       A_p_dipolar=-result.K_p/entrance_wave_number,
                       A_f_dipolar=-result.K_f/entrance_wave_number)
    payload["units_json"] = np.asarray(json.dumps(units, indent=2))
    np.savez_compressed(path, **payload)
    return path

