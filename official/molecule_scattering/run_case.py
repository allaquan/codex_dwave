"""Command-line entry point for one complete double-microwave parameter point."""
from __future__ import annotations

import argparse

from .model import Parameters
from .scattering import CoupledConfig
from .workflow import SpectrumConfig, run_full_calculation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--species", choices=("NaCs", "KAg"), required=True)
    parser.add_argument("--delta-sigma", type=float, required=True)
    parser.add_argument("--omega-sigma", type=float, required=True)
    parser.add_argument("--delta-pi", type=float, required=True)
    parser.add_argument("--omega-pi", type=float, required=True)
    parser.add_argument("--energy-nK", type=float, required=True)
    parser.add_argument("--lmax", type=int, default=6)
    parser.add_argument("--parity", choices=("even", "odd"), default="even")
    parser.add_argument("--ncut", type=int, default=3)
    parser.add_argument("--phase-step", type=float, default=0.15)
    parser.add_argument("--max-step", type=float, default=4.0)
    parser.add_argument("--tail-phase-step", type=float, default=0.25)
    parser.add_argument("--tail-max-step", type=float, default=20_000.0)
    parser.add_argument("--adiabat-points", type=int, default=300)
    parser.add_argument("--skip-spectra", action="store_true")
    parser.add_argument("--skip-lossless-check", action="store_true")
    args = parser.parse_args()
    parameters = Parameters(
        species=args.species, delta_sigma_MHz=args.delta_sigma,
        omega_sigma_MHz=args.omega_sigma, delta_pi_MHz=args.delta_pi,
        omega_pi_MHz=args.omega_pi, collision_energy_nK=args.energy_nK,
    )
    first_L = 0 if args.parity == "even" else 1
    if args.lmax < (2 if args.parity == "even" else 3):
        parser.error("lmax must include the d wave (even) or f wave (odd)")
    scattering = CoupledConfig(
        L_values=tuple(range(first_L, args.lmax+1, 2)),
        total_projections=tuple(range(-2 if args.parity == "even" else -3,
                                       (2 if args.parity == "even" else 3)+1)),
        ncut=args.ncut,
        phase_step=args.phase_step, max_step=args.max_step,
        tail_phase_step=args.tail_phase_step, tail_max_step=args.tail_max_step,
        run_lossless_check=not args.skip_lossless_check,
    )
    spectra = SpectrumConfig(points=args.adiabat_points)
    run_full_calculation(
        parameters, args.out, scattering, spectra,
        save_spectra=not args.skip_spectra,
    )
    print(args.out)


if __name__ == "__main__":
    main()
