"""High-level reusable workflow for one comprehensive parameter point."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional

import numpy as np

from .adiabatic import compute_entrance_spectrum
from .model import Parameters
from .observables import summarize_entrance_observables, summarize_odd_entrance_observables
from .scattering import CoupledConfig, run_coupled_scattering, save_result


@dataclass(frozen=True)
class SpectrumConfig:
    r_min_bohr: float = 20.0
    r_max_bohr: float = 60_000.0
    points: int = 300

    def radii(self):
        return np.geomspace(self.r_min_bohr, self.r_max_bohr, self.points)


def save_spectrum(spectrum, path, parameters, scattering_config, spectrum_config):
    np.savez_compressed(
        path,
        radii_bohr=spectrum.radii_bohr,
        energies_hartree=spectrum.energies_hartree,
        entrance_labels=np.asarray(spectrum.entrance_labels, dtype=int),
        entrance_curve_indices=spectrum.entrance_curve_indices,
        entrance_potentials_hartree=spectrum.entrance_potentials_hartree,
        entrance_outer_overlaps=spectrum.entrance_outer_overlaps,
        minimum_step_overlaps=spectrum.minimum_step_overlaps,
        parameters_json=np.asarray(json.dumps(asdict(parameters), sort_keys=True)),
        scattering_config_json=np.asarray(json.dumps(asdict(scattering_config), sort_keys=True)),
        spectrum_config_json=np.asarray(json.dumps(asdict(spectrum_config), sort_keys=True)),
        units_json=np.asarray(json.dumps({
            "radii_bohr": "a0", "energies_hartree": "Eh",
            "entrance_potentials_hartree": "Eh",
        }, sort_keys=True)),
    )


def run_full_calculation(parameters: Parameters, output_directory,
                         scattering_config: Optional[CoupledConfig] = None,
                         spectrum_config: Optional[SpectrumConfig] = None,
                         *, save_spectra=True):
    """Run one point and save scattering, five spectra, summary and manifest."""
    scattering_config = CoupledConfig() if scattering_config is None else scattering_config
    spectrum_config = SpectrumConfig() if spectrum_config is None else spectrum_config
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    files = []
    if save_spectra:
        radii = spectrum_config.radii()
        for M in scattering_config.total_projections:
            spectrum = compute_entrance_spectrum(
                parameters, M, L_values=scattering_config.L_values,
                ncut=scattering_config.ncut, radii_bohr=radii,
            )
            path = output/f"adiabatic_M{M:+d}.npz"
            save_spectrum(spectrum, path, parameters, scattering_config, spectrum_config)
            files.append(path.name)
    result = run_coupled_scattering(parameters, scattering_config)
    scattering_path = save_result(result, output/"coupled_scattering.npz")
    files.append(scattering_path.name)
    if scattering_config.parity == "even":
        summary = summarize_entrance_observables(result)
        payload = dict(
        wave_number_bohr_inverse=summary.wave_number_bohr_inverse,
        relative_velocity_au=summary.relative_velocity_au,
        s_channel_index=summary.s_channel_index,
        d_channel_indices=summary.d_channel_indices,
        d_m_values=summary.d_m_values,
        a_s_bohr=np.asarray(summary.a_s_bohr), K_s=np.asarray(summary.K_s),
        K_d_diagonal=summary.K_d_diagonal,
        A_d_dipolar_diagonal_bohr=summary.A_d_dipolar_diagonal_bohr,
        A_d_wigner_diagonal_bohr5=summary.A_d_wigner_diagonal_bohr5,
        A_d_wigner_fifth_roots_bohr=summary.A_d_wigner_fifth_roots_bohr,
        elastic_cross_sections_bohr2=summary.elastic_cross_sections_bohr2,
        total_removal_probabilities=summary.total_removal_probabilities,
        capture_probabilities=summary.capture_probabilities,
        floquet_inelastic_probabilities=summary.floquet_inelastic_probabilities,
        elastic_rates_cm3_s=summary.elastic_rates_cm3_s,
        total_removal_rates_cm3_s=summary.total_removal_rates_cm3_s,
        )
    else:
        summary = summarize_odd_entrance_observables(result)
        payload = dict(
            wave_number_bohr_inverse=summary.wave_number_bohr_inverse,
            relative_velocity_au=summary.relative_velocity_au,
            p_channel_indices=summary.p_channel_indices,
            p_m_values=summary.p_m_values,
            f_channel_indices=summary.f_channel_indices,
            f_m_values=summary.f_m_values,
            K_p=summary.K_p, K_f=summary.K_f,
            K_p_diagonal=np.diag(summary.K_p),
            K_f_diagonal=np.diag(summary.K_f),
            A_p_dipolar=summary.A_p_dipolar,
            A_f_dipolar=summary.A_f_dipolar,
            elastic_cross_sections_bohr2=summary.elastic_cross_sections_bohr2,
            total_removal_probabilities=summary.total_removal_probabilities,
            capture_probabilities=summary.capture_probabilities,
            floquet_inelastic_probabilities=summary.floquet_inelastic_probabilities,
            elastic_rates_cm3_s=summary.elastic_rates_cm3_s,
            total_removal_rates_cm3_s=summary.total_removal_rates_cm3_s,
        )
    payload["parity"] = np.asarray(scattering_config.parity)
    np.savez_compressed(output/"entrance_observables.npz", **payload)
    files.append("entrance_observables.npz")
    manifest = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": asdict(parameters),
        "scattering_config": asdict(scattering_config),
        "spectrum_config": asdict(spectrum_config),
        "files": files,
        "elapsed_seconds": result.diagnostics["elapsed_seconds"],
        "diagnostics": result.diagnostics,
    }
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return result
