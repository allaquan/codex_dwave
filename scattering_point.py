"""Focused s (M=0) and d,+2 (M=2) entrance scattering observables."""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from dataclasses import replace
import json
import time

import numpy as np

from molecule_scattering import CoupledConfig, Parameters
from molecule_scattering.model import single_dressed
from molecule_scattering.numerics import KB_HARTREE_PER_K
from molecule_scattering.scattering import _solve_sector


def config_for_profile(profile: str) -> CoupledConfig:
    """Explore reproduces the earlier quick scans; validate uses conservative steps."""
    base = replace(CoupledConfig(), open_tolerance=0.0,
                   run_lossless_check=False, progress=False,
                   L_values=(0, 2, 4, 6), ncut=3)
    if profile == "explore":
        return replace(base, phase_step=1.0, max_step=100.0,
                       tail_max_step=100_000.0)
    if profile == "validate":
        return base
    raise ValueError(f"unknown profile: {profile}")


def calculate(*, species: str, energy_nK: float, delta_sigma_MHz: float,
              omega_sigma_MHz: float, delta_pi_MHz: float,
              omega_pi_MHz: float, profile: str = "explore",
              sector: str = "both") -> dict:
    if energy_nK <= 0:
        raise ValueError("energy_nK must be positive")
    if sector not in ("s", "d", "both"):
        raise ValueError("sector must be s, d, or both")
    p = Parameters(species=species, delta_sigma_MHz=delta_sigma_MHz,
                   omega_sigma_MHz=omega_sigma_MHz, delta_pi_MHz=delta_pi_MHz,
                   omega_pi_MHz=omega_pi_MHz, collision_energy_nK=energy_nK)
    energy_hartree = energy_nK * 1e-9 * KB_HARTREE_PER_K
    total_energy = 2 * single_dressed(p)[0] + energy_hartree
    k = float(np.sqrt(2 * p.mu * energy_hartree))
    cfg = config_for_profile(profile)
    result = dict(species=species, energy_nK=energy_nK,
                  delta_sigma_MHz=delta_sigma_MHz,
                  omega_sigma_MHz=omega_sigma_MHz,
                  delta_pi_MHz=delta_pi_MHz, omega_pi_MHz=omega_pi_MHz,
                  profile=profile, sector=sector)
    start = time.monotonic()
    if sector in ("s", "both"):
        block = _solve_sector(p, 0, total_energy, cfg)
        index = next(i for i, ch in enumerate(block.channels)
                     if ch["L"] == 0 and ch["mL"] == 0)
        S = block.S[index, index]
        a = (1 - S) / (1j * k * (1 + S))
        result.update(Rea=float(a.real), Ima=float(a.imag),
                      s_match_error=float(block.diagnostics["match_radius_relative_S_error"]))
    if sector in ("d", "both"):
        block = _solve_sector(p, 2, total_energy, cfg)
        index = next(i for i, ch in enumerate(block.channels)
                     if ch["L"] == 2 and ch["mL"] == 2)
        S = block.S[index, index]
        K = 1j * (1 - S) / (1 + S)
        scaled_real = float((-K / k**5).real)
        result.update(a2=float(np.sign(scaled_real) * abs(scaled_real)**0.2),
                      ReK=float(K.real), ImK=float(K.imag),
                      ReInvK=float((1 / K).real),
                      d_match_error=float(block.diagnostics["match_radius_relative_S_error"]))
    result["seconds"] = time.monotonic() - start
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("KAg", "NaCs"), default="KAg")
    parser.add_argument("--energy", type=float, required=True, help="collision energy in nK")
    for name in ("delta-sigma", "omega-sigma", "delta-pi", "omega-pi"):
        parser.add_argument("--" + name, type=float, required=True, help="MHz")
    parser.add_argument("--profile", choices=("explore", "validate"), default="explore")
    parser.add_argument("--sector", choices=("s", "d", "both"), default="both")
    args = parser.parse_args()
    result = calculate(species=args.species, energy_nK=args.energy,
                       delta_sigma_MHz=args.delta_sigma,
                       omega_sigma_MHz=args.omega_sigma,
                       delta_pi_MHz=args.delta_pi, omega_pi_MHz=args.omega_pi,
                       profile=args.profile, sector=args.sector)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
