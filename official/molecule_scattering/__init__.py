"""Reusable full coupled-channel double-microwave molecular scattering."""

from .model import Parameters, SectorMatrices, build_sector_matrices
from .adiabatic import AdiabaticSpectrum, compute_entrance_spectrum
from .scattering import CoupledConfig, CoupledResult, run_coupled_scattering, save_result
from .bound import BoundStates, save_bound_states, solve_bound_states, solve_spectrum_bound_states
from .observables import (EntranceObservables, OddEntranceObservables, principal_fifth_root,
                          summarize_entrance_observables, summarize_odd_entrance_observables)
from .workflow import SpectrumConfig, run_full_calculation, save_spectrum
from .io import load_result, read_json_field

__all__ = [
    "Parameters", "SectorMatrices", "build_sector_matrices",
    "AdiabaticSpectrum", "compute_entrance_spectrum",
    "CoupledConfig", "CoupledResult", "run_coupled_scattering", "save_result",
    "BoundStates", "save_bound_states", "solve_bound_states", "solve_spectrum_bound_states",
    "EntranceObservables", "OddEntranceObservables", "principal_fifth_root",
    "summarize_entrance_observables", "summarize_odd_entrance_observables",
    "SpectrumConfig", "run_full_calculation", "save_spectrum",
    "load_result", "read_json_field",
]

