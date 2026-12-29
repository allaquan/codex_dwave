#!/usr/bin/env python3
"""Slurm array scan over collision energy and pi-microwave Rabi frequency."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import uuid

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from molecule_scattering import (
    CoupledConfig, Parameters, principal_fifth_root,
    run_coupled_scattering, summarize_entrance_observables,
    summarize_odd_entrance_observables,
)

HERE = Path(__file__).resolve().parent
DEFAULT_SAVE_ROOT = HERE.parent / "save" / "scans"
SPECIES_DEFAULTS = {
    "NaCs": dict(delta_sigma_MHz=4.0, omega_sigma_MHz=24.2,
                 delta_pi_MHz=26.0, omega_pi_center_MHz=11.0),
    "KAg": dict(delta_sigma_MHz=4.0, omega_sigma_MHz=6.0,
                delta_pi_MHz=54.0, omega_pi_center_MHz=11.0),
}
N_CHANNELS = 16

# name: (point shape, dtype). These are combined into heatmap-ready arrays.
POINT_SPECS = {
    "a_s_bohr": ((), np.complex128),
    "K_s": ((), np.complex128),
    "K_d": ((5, 5), np.complex128),
    "K_d_diagonal": ((5,), np.complex128),
    "A_d_dipolar_bohr": ((5, 5), np.complex128),
    "A_d_wigner_bohr5": ((5, 5), np.complex128),
    "d_principal_fifth_roots_bohr": ((5,), np.complex128),
    "d_signed_real_fifth_roots_bohr": ((5,), np.float64),
    "S": ((N_CHANNELS, N_CHANNELS), np.complex128),
    "K": ((N_CHANNELS, N_CHANNELS), np.complex128),
    "cross_section_matrix_bohr2": ((N_CHANNELS, N_CHANNELS), np.float64),
    "loss_probability_all": ((N_CHANNELS,), np.float64),
    "loss_cross_section_bohr2_all": ((N_CHANNELS,), np.float64),
    "capture_probability_all": ((N_CHANNELS,), np.float64),
    "floquet_inelastic_probability_all": ((N_CHANNELS,), np.float64),
    "elastic_cross_sections_bohr2": ((6,), np.float64),
    "total_removal_probabilities": ((6,), np.float64),
    "capture_probabilities": ((6,), np.float64),
    "floquet_inelastic_probabilities": ((6,), np.float64),
    "elastic_rates_cm3_s": ((6,), np.float64),
    "total_removal_rates_cm3_s": ((6,), np.float64),
    "channel_threshold_hartree": ((N_CHANNELS,), np.float64),
    "channel_wave_number_bohr_inverse": ((N_CHANNELS,), np.float64),
    "channel_entrance_overlap": ((N_CHANNELS,), np.float64),
    "channel_sector_M": ((N_CHANNELS,), np.int64),
    "channel_L": ((N_CHANNELS,), np.int64),
    "channel_mL": ((N_CHANNELS,), np.int64),
    "channel_internal_branch": ((N_CHANNELS,), np.int64),
    "match_relative_S_error": ((), np.float64),
    "match_relative_a_s_error": ((), np.float64),
    "match_relative_K_d_error": ((), np.float64),
    "minimum_loss_defect_eigenvalue": ((), np.float64),
    "channel_elimination_relative_error": ((), np.float64),
    "elapsed_seconds": ((), np.float64),
}

ODD_CHANNELS = 17  # L=1,3,5 with entrance M=-3..3
ODD_POINT_SPECS = {
    "K_p": ((3, 3), np.complex128),
    "K_p_diagonal": ((3,), np.complex128),
    "K_f": ((7, 7), np.complex128),
    "K_f_diagonal": ((7,), np.complex128),
    "A_p_dipolar_bohr": ((3, 3), np.complex128),
    "A_f_dipolar_bohr": ((7, 7), np.complex128),
    "S": ((ODD_CHANNELS, ODD_CHANNELS), np.complex128),
    "K": ((ODD_CHANNELS, ODD_CHANNELS), np.complex128),
    "cross_section_matrix_bohr2": ((ODD_CHANNELS, ODD_CHANNELS), np.float64),
    "loss_probability_all": ((ODD_CHANNELS,), np.float64),
    "loss_cross_section_bohr2_all": ((ODD_CHANNELS,), np.float64),
    "capture_probability_all": ((ODD_CHANNELS,), np.float64),
    "floquet_inelastic_probability_all": ((ODD_CHANNELS,), np.float64),
    "elastic_cross_sections_bohr2": ((10,), np.float64),
    "total_removal_probabilities": ((10,), np.float64),
    "capture_probabilities": ((10,), np.float64),
    "floquet_inelastic_probabilities": ((10,), np.float64),
    "elastic_rates_cm3_s": ((10,), np.float64),
    "total_removal_rates_cm3_s": ((10,), np.float64),
    "channel_threshold_hartree": ((ODD_CHANNELS,), np.float64),
    "channel_wave_number_bohr_inverse": ((ODD_CHANNELS,), np.float64),
    "channel_entrance_overlap": ((ODD_CHANNELS,), np.float64),
    "channel_sector_M": ((ODD_CHANNELS,), np.int64),
    "channel_L": ((ODD_CHANNELS,), np.int64),
    "channel_mL": ((ODD_CHANNELS,), np.int64),
    "channel_internal_branch": ((ODD_CHANNELS,), np.int64),
    "match_relative_S_error": ((), np.float64),
    "match_relative_K_p_error": ((), np.float64),
    "match_relative_K_f_error": ((), np.float64),
    "minimum_loss_defect_eigenvalue": ((), np.float64),
    "channel_elimination_relative_error": ((), np.float64),
    "elapsed_seconds": ((), np.float64),
}


def point_specs(manifest):
    return ODD_POINT_SPECS if manifest.get("parity", "even") == "odd" else POINT_SPECS


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True)+"\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".point-", suffix=".npz", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def source_hash():
    files = [HERE/"scan.py", HERE/"run_scan.sh", HERE/"slurm_task.sh",
             HERE/"slurm_collect.sh"]
    files += sorted((HERE/"molecule_scattering").glob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(HERE).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def decimal_axis(center_text, width_text, step_text):
    try:
        center, width, step = map(Decimal, (center_text, width_text, step_text))
    except InvalidOperation as exc:
        raise ValueError("omega-pi center, width and step must be decimal numbers") from exc
    if not all(value.is_finite() for value in (center, width, step)):
        raise ValueError("omega-pi axis values must be finite")
    if width < 0 or step <= 0 or width/step != (width/step).to_integral_value():
        raise ValueError("omega-pi width must be nonnegative and exactly divisible by its step")
    count = int(width/step)
    return [float(center+offset*step) for offset in range(-count, count+1)]


def normalized_species(value):
    species = {"nacs": "NaCs", "kag": "KAg"}.get(value.lower())
    if species is None:
        raise ValueError("species must be NaCs or KAg")
    return species


def config_dict(parity="even"):
    # Zero is required here: 1e-15 Eh corresponds to about 0.316 nK and would
    # incorrectly classify the lowest-energy entrance channels as closed.
    config = replace(
        CoupledConfig(),
        L_values=(0, 2, 4, 6) if parity == "even" else (1, 3, 5),
        total_projections=tuple(range(-2, 3)) if parity == "even" else tuple(range(-3, 4)),
        open_tolerance=0.0,
        run_lossless_check=False, progress=False,
    )
    return asdict(config)


def scan_spec(args):
    species = normalized_species(args.species)
    defaults = SPECIES_DEFAULTS[species]
    if args.energy_min_nK <= 0 or args.energy_max_nK <= args.energy_min_nK:
        raise ValueError("require 0 < energy-min-nK < energy-max-nK")
    if args.energy_points < 2 or args.points_per_job < 1:
        raise ValueError("energy-points must be at least 2 and points-per-job positive")
    if args.max_concurrent is not None and args.max_concurrent < 1:
        raise ValueError("max-concurrent must be positive")
    center = (defaults["omega_pi_center_MHz"] if args.omega_pi_center is None
              else args.omega_pi_center)
    omega_pi = decimal_axis(str(center), args.omega_pi_width, args.omega_pi_step)
    energies = np.geomspace(
        args.energy_min_nK, args.energy_max_nK, args.energy_points
    ).tolist()
    lasers = {
        "delta_sigma_MHz": defaults["delta_sigma_MHz"] if args.delta_sigma is None else args.delta_sigma,
        "omega_sigma_MHz": defaults["omega_sigma_MHz"] if args.omega_sigma is None else args.omega_sigma,
        "delta_pi_MHz": defaults["delta_pi_MHz"] if args.delta_pi is None else args.delta_pi,
        "omega_pi_center_MHz": float(center),
    }
    spec = {
        "schema_version": 1, "species": species, "lasers": lasers,
        "collision_energy_nK": energies, "omega_pi_MHz": omega_pi,
        "parity": args.parity,
        "input_channel_order": (["s", "d-2", "d-1", "d0", "d+1", "d+2"]
                                if args.parity == "even" else
                                [f"p{m:+d}" for m in range(-1, 2)] +
                                [f"f{m:+d}" for m in range(-3, 4)]),
        "points_per_job": args.points_per_job, "config": config_dict(args.parity),
        "source_sha256": source_hash(),
    }
    spec["d_m_values" if args.parity == "even" else "p_m_values"] = (
        [-2, -1, 0, 1, 2] if args.parity == "even" else [-1, 0, 1])
    if args.parity == "odd":
        spec["f_m_values"] = list(range(-3, 4))
    spec["total_points"] = len(energies)*len(omega_pi)
    spec["array_jobs"] = math.ceil(spec["total_points"]/args.points_per_job)
    spec["settings_sha256"] = hashlib.sha256(canonical_json(spec).encode()).hexdigest()
    return spec


def create_run(spec, save_root):
    root = Path(save_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root/f"{spec['species']}_{tag}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir()
    for name in ("points", "failures", "logs"):
        (run_dir/name).mkdir()
    atomic_json(run_dir/"manifest.json", spec)
    return run_dir


def load_manifest(run_dir, verify_code=True):
    run_dir = Path(run_dir).expanduser().resolve()
    manifest = json.loads((run_dir/"manifest.json").read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported manifest version")
    if verify_code and manifest["source_sha256"] != source_hash():
        raise ValueError("code differs from the submitted scan; use its original uploaded_files")
    return run_dir, manifest


def point_path(run_dir, index):
    return run_dir/"points"/f"p{index:06d}.npz"


def failure_path(run_dir, index):
    return run_dir/"failures"/f"p{index:06d}.json"


def point_coordinates(manifest, index):
    n_omega = len(manifest["omega_pi_MHz"])
    row, column = divmod(index, n_omega)
    return (row, column, manifest["collision_energy_nK"][row],
            manifest["omega_pi_MHz"][column])


def read_point(path, manifest, index):
    with np.load(path, allow_pickle=False) as point:
        if str(point["settings_sha256"]) != manifest["settings_sha256"]:
            raise ValueError("settings hash does not match")
        if int(point["point_index"]) != index:
            raise ValueError("point index does not match")
        values = {}
        for field, (shape, _) in point_specs(manifest).items():
            if field not in point or np.asarray(point[field]).shape != shape:
                raise ValueError(f"missing field or wrong shape: {field}")
            value = np.asarray(point[field])
            if not np.all(np.isfinite(value)):
                raise ValueError(f"nonfinite field: {field}")
            values[field] = value.copy()
        return values


def pending_tasks(run_dir, manifest):
    pending = []
    count = manifest["points_per_job"]
    for task in range(manifest["array_jobs"]):
        for index in range(task*count, min((task+1)*count, manifest["total_points"])):
            try:
                if point_path(run_dir, index).exists():
                    read_point(point_path(run_dir, index), manifest, index)
                    continue
            except Exception:
                pass
            pending.append(task)
            break
    return pending


def array_expression(task_ids):
    groups = []
    start = previous = task_ids[0]
    for current in task_ids[1:]:
        if current == previous+1:
            previous = current
        else:
            groups.append(str(start) if start == previous else f"{start}-{previous}")
            start = previous = current
    groups.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(groups)


def submit(args):
    if shutil.which("sbatch") is None:
        raise RuntimeError("sbatch is unavailable; submit from a Slurm login node")
    new_run = not args.resume
    if args.resume:
        run_dir, manifest = load_manifest(args.resume)
    else:
        manifest = scan_spec(args)
        run_dir = create_run(manifest, args.save_root)
    tasks = pending_tasks(run_dir, manifest)
    print(f"Scan: {run_dir}", flush=True)
    print(f"Grid: {len(manifest['collision_energy_nK'])} x {len(manifest['omega_pi_MHz'])} "
          f"= {manifest['total_points']} points; {len(tasks)} array tasks", flush=True)
    if not tasks:
        return collect(run_dir)
    python = Path(os.path.abspath(os.path.expanduser(args.python)))
    if not python.exists():
        raise ValueError(f"Python executable does not exist: {python}")
    common = [f"--time={args.time}", f"--mem={args.mem}", "--nodes=1",
              "--ntasks=1", "--cpus-per-task=1"]
    if args.account:
        common.insert(0, f"--account={args.account}")
    if args.partition:
        common.insert(0, f"--partition={args.partition}")
    task_command = [
        "sbatch", "--parsable", "--export=ALL",
        "--array="+array_expression(tasks)+(f"%{args.max_concurrent}" if args.max_concurrent else ""),
        *common,
        f"--output={run_dir/'logs'/'task-%A_%a.out'}",
        f"--error={run_dir/'logs'/'task-%A_%a.err'}",
        str(HERE/"slurm_task.sh"), str(run_dir), str(python), str(HERE/"scan.py"),
    ]
    try:
        array_id = subprocess.check_output(task_command, text=True).strip().split(";")[0]
    except subprocess.CalledProcessError:
        if new_run:
            shutil.rmtree(run_dir)
        raise
    print(f"Array job ID: {array_id}", flush=True)
    collector_command = [
        "sbatch", "--parsable", "--export=ALL", f"--dependency=afterany:{array_id}",
        "--time=00:30:00", "--mem=4G", "--nodes=1", "--ntasks=1", "--cpus-per-task=1",
        f"--output={run_dir/'logs'/'collect-%j.out'}",
        f"--error={run_dir/'logs'/'collect-%j.err'}",
        str(HERE/"slurm_collect.sh"), str(run_dir), str(python), str(HERE/"scan.py"),
    ]
    if args.account:
        collector_command.insert(3, f"--account={args.account}")
    if args.partition:
        collector_command.insert(3, f"--partition={args.partition}")
    collector_id = subprocess.check_output(collector_command, text=True).strip().split(";")[0]
    atomic_json(run_dir/"submission.json", {
        "array_job_id": array_id, "collector_job_id": collector_id,
    })
    print(f"Collector job ID: {collector_id}", flush=True)
    print(f"When complete, download: {run_dir/'results.npz'}", flush=True)


def config_from_manifest(manifest):
    values = dict(manifest["config"])
    values["L_values"] = tuple(values["L_values"])
    values["total_projections"] = tuple(values["total_projections"])
    return CoupledConfig(**values)


def point_arrays(result):
    parity = result.config.parity
    summary = (summarize_entrance_observables(result) if parity == "even"
               else summarize_odd_entrance_observables(result))
    channel = result.channels
    expected = N_CHANNELS if parity == "even" else ODD_CHANNELS
    if result.S.shape != (expected, expected):
        raise RuntimeError(f"expected {expected} entrance channels, found {result.S.shape}")
    values = {
        "S": result.S, "K": result.K,
        "cross_section_matrix_bohr2": result.cross_section_matrix,
        "loss_probability_all": result.loss_probability,
        "loss_cross_section_bohr2_all": result.loss_cross_section,
        "capture_probability_all": result.capture_probability_at_decoupling,
        "floquet_inelastic_probability_all": result.inelastic_probability_at_decoupling,
        "elastic_cross_sections_bohr2": summary.elastic_cross_sections_bohr2,
        "total_removal_probabilities": summary.total_removal_probabilities,
        "capture_probabilities": summary.capture_probabilities,
        "floquet_inelastic_probabilities": summary.floquet_inelastic_probabilities,
        "elastic_rates_cm3_s": summary.elastic_rates_cm3_s,
        "total_removal_rates_cm3_s": summary.total_removal_rates_cm3_s,
        "channel_threshold_hartree": np.array([c["threshold_hartree"] for c in channel]),
        "channel_wave_number_bohr_inverse": np.array([c["wave_number"] for c in channel]),
        "channel_entrance_overlap": np.array([c["entrance_overlap"] for c in channel]),
        "channel_sector_M": np.array([c["sector_M"] for c in channel]),
        "channel_L": np.array([c["L"] for c in channel]),
        "channel_mL": np.array([c["mL"] for c in channel]),
        "channel_internal_branch": np.array([c["internal_branch"] for c in channel]),
        "match_relative_S_error": result.diagnostics["match_radius_relative_S_error"],
        "minimum_loss_defect_eigenvalue": result.diagnostics["minimum_loss_defect_eigenvalue"],
        "channel_elimination_relative_error": result.diagnostics["maximum_channel_elimination_relative_error"],
        "elapsed_seconds": result.diagnostics["elapsed_seconds"],
    }
    if parity == "even":
        diagonal_wigner = np.diag(result.A_d_wigner)
        values.update({
            "a_s_bohr": result.a_s, "K_s": summary.K_s,
            "K_d": result.K_d, "K_d_diagonal": np.diag(result.K_d),
            "A_d_dipolar_bohr": -result.K_d/summary.wave_number_bohr_inverse,
            "A_d_wigner_bohr5": result.A_d_wigner,
            "d_principal_fifth_roots_bohr": principal_fifth_root(diagonal_wigner),
            "d_signed_real_fifth_roots_bohr": np.sign(diagonal_wigner.real)*np.abs(diagonal_wigner.real)**0.2,
            "match_relative_a_s_error": result.diagnostics["match_radius_relative_a_s_error"],
            "match_relative_K_d_error": result.diagnostics["match_radius_relative_K_d_error"],
        })
    else:
        values.update({
            "K_p": result.K_p, "K_p_diagonal": np.diag(result.K_p),
            "K_f": result.K_f, "K_f_diagonal": np.diag(result.K_f),
            "A_p_dipolar_bohr": summary.A_p_dipolar,
            "A_f_dipolar_bohr": summary.A_f_dipolar,
            "match_relative_K_p_error": result.diagnostics["match_radius_relative_K_p_error"],
            "match_relative_K_f_error": result.diagnostics["match_radius_relative_K_f_error"],
        })
    return values


def run_task(args):
    run_dir, manifest = load_manifest(args.run_dir)
    if not 0 <= args.task_id < manifest["array_jobs"]:
        raise ValueError("task ID is outside the array")
    config = config_from_manifest(manifest)
    start = args.task_id*manifest["points_per_job"]
    stop = min(start+manifest["points_per_job"], manifest["total_points"])
    failures = 0
    for index in range(start, stop):
        path = point_path(run_dir, index)
        try:
            if path.exists():
                read_point(path, manifest, index)
                print(f"point {index}: already complete", flush=True)
                continue
        except Exception as exc:
            print(f"point {index}: invalid checkpoint ({exc}); recalculating", flush=True)
        row, column, energy, omega_pi = point_coordinates(manifest, index)
        print(f"point {index}: {manifest['species']} E={energy:.8g} nK, "
              f"Omega_pi={omega_pi:g} MHz", flush=True)
        try:
            lasers = manifest["lasers"]
            parameters = Parameters(
                species=manifest["species"],
                delta_sigma_MHz=lasers["delta_sigma_MHz"],
                omega_sigma_MHz=lasers["omega_sigma_MHz"],
                delta_pi_MHz=lasers["delta_pi_MHz"],
                omega_pi_MHz=omega_pi, collision_energy_nK=energy,
            )
            result = run_coupled_scattering(parameters, config)
            arrays = {
                "settings_sha256": np.asarray(manifest["settings_sha256"]),
                "point_index": np.asarray(index), "row": np.asarray(row),
                "column": np.asarray(column), "collision_energy_nK": np.asarray(energy),
                "omega_pi_MHz": np.asarray(omega_pi),
            }
            arrays.update({name: np.asarray(value) for name, value in point_arrays(result).items()})
            atomic_npz(path, arrays)
            failure_path(run_dir, index).unlink(missing_ok=True)
            print(f"point {index}: done in {result.diagnostics['elapsed_seconds']/60:.2f} min", flush=True)
        except Exception as exc:
            failures += 1
            atomic_json(failure_path(run_dir, index), {
                "point_index": index, "collision_energy_nK": energy,
                "omega_pi_MHz": omega_pi, "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            print(f"point {index}: FAILED: {exc}", file=sys.stderr, flush=True)
    return 1 if failures else 0


def collect(run_dir):
    run_dir, manifest = load_manifest(run_dir)
    grid_shape = (len(manifest["collision_energy_nK"]), len(manifest["omega_pi_MHz"]))
    state = {}
    for field, (point_shape, dtype) in point_specs(manifest).items():
        fill = -1 if np.issubdtype(dtype, np.integer) else np.nan
        state[field] = np.full(grid_shape+point_shape, fill, dtype=dtype)
    status = np.zeros(grid_shape, dtype=np.int8)
    errors = np.full(grid_shape, "", dtype="<U300")
    for index in range(manifest["total_points"]):
        row, column, _, _ = point_coordinates(manifest, index)
        path = point_path(run_dir, index)
        if path.exists():
            try:
                values = read_point(path, manifest, index)
                for field, value in values.items():
                    state[field][row, column] = value
                status[row, column] = 1
                continue
            except Exception as exc:
                errors[row, column] = f"Invalid checkpoint: {exc}"[:300]
        failure = failure_path(run_dir, index)
        if failure.exists():
            status[row, column] = -1
            errors[row, column] = json.loads(failure.read_text())["error"][:300]
    done = int(np.count_nonzero(status == 1))
    failed = int(np.count_nonzero(status == -1))
    complete = done == manifest["total_points"]
    output = run_dir/("results.npz" if complete else "results_partial.npz")
    atomic_npz(output, {
        "species": np.asarray(manifest["species"]),
        "collision_energy_nK": np.asarray(manifest["collision_energy_nK"]),
        "omega_pi_MHz": np.asarray(manifest["omega_pi_MHz"]),
        **({"d_m_values": np.arange(-2, 3)} if manifest.get("parity", "even") == "even"
           else {"p_m_values": np.arange(-1, 2), "f_m_values": np.arange(-3, 4)}),
        "parity": np.asarray(manifest.get("parity", "even")),
        "input_channel_order": np.asarray(manifest["input_channel_order"]),
        "status": status, "error_message": errors,
        "config_json": np.asarray(canonical_json(manifest["config"])),
        "manifest_json": np.asarray(canonical_json(manifest)), **state,
    })
    if complete:
        (run_dir/"results_partial.npz").unlink(missing_ok=True)
    atomic_json(run_dir/"summary.json", {
        "complete": complete, "completed_points": done, "failed_points": failed,
        "pending_points": manifest["total_points"]-done-failed,
        "total_points": manifest["total_points"], "results_file": output.name,
    })
    print(f"{done}/{manifest['total_points']} complete; {failed} failed; saved {output}")
    return 0 if complete else 1


def show_status(run_dir):
    run_dir, manifest = load_manifest(run_dir, verify_code=False)
    pending = pending_tasks(run_dir, manifest)
    done = manifest["total_points"]-sum(
        min(manifest["points_per_job"], manifest["total_points"]-task*manifest["points_per_job"])
        for task in pending
    )
    # Count directly because a partially complete task makes the estimate above conservative.
    done = sum(point_path(run_dir, index).exists() for index in range(manifest["total_points"]))
    print(f"{run_dir}\n{done}/{manifest['total_points']} checkpoint files present; "
          f"{len(pending)}/{manifest['array_jobs']} tasks have unfinished points")
    if (run_dir/"summary.json").exists():
        print((run_dir/"summary.json").read_text().strip())


def repair_low_energy_manifest(run_dir):
    """Migrate the original 1e-15-Eh cutoff without invalidating checkpoints."""
    run_dir, manifest = load_manifest(run_dir, verify_code=False)
    old_value = float(manifest["config"].get("open_tolerance", 1.0e-15))
    if old_value == 0.0:
        manifest["source_sha256"] = source_hash()
        atomic_json(run_dir/"manifest.json", manifest)
        print(f"{run_dir}: open_tolerance is already zero; refreshed source hash")
        return 0
    if not np.isclose(old_value, 1.0e-15, rtol=0.0, atol=1.0e-30):
        raise ValueError(
            f"refusing automatic migration from unexpected open_tolerance={old_value}"
        )
    manifest["config"]["open_tolerance"] = 0.0
    manifest["source_sha256"] = source_hash()
    manifest.setdefault("migrations", []).append({
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "name": "open_tolerance_1e-15_to_zero",
        "reason": "Keep positive entrance collision energies below 0.316 nK open",
        "completed_checkpoint_hash_preserved": True,
    })
    # Deliberately preserve settings_sha256: the completed points are valid,
    # and checkpoint identity must remain stable for an in-place resume.
    atomic_json(run_dir/"manifest.json", manifest)
    print(f"{run_dir}: changed open_tolerance from {old_value:g} to 0; "
          "completed checkpoints remain valid")
    return 0


def add_scan_options(parser, include_submit=False):
    parser.add_argument("--species", default="NaCs")
    parser.add_argument("--parity", choices=("even", "odd"), default="even")
    parser.add_argument("--energy-min-nK", type=float, default=0.01)
    parser.add_argument("--energy-max-nK", type=float, default=4000.0)
    parser.add_argument("--energy-points", type=int, default=80)
    parser.add_argument("--omega-pi-center", type=float)
    parser.add_argument("--omega-pi-width", default="2.0")
    parser.add_argument("--omega-pi-step", default="0.1")
    parser.add_argument("--delta-sigma", type=float)
    parser.add_argument("--omega-sigma", type=float)
    parser.add_argument("--delta-pi", type=float)
    parser.add_argument("--points-per-job", type=int, default=5)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--save-root", default=str(DEFAULT_SAVE_ROOT))
    if include_submit:
        parser.add_argument("--resume")
        parser.add_argument("--time", default="08:00:00")
        parser.add_argument("--mem", default="4G")
        parser.add_argument("--python", default=sys.executable)
        parser.add_argument("--account")
        parser.add_argument("--partition")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    add_scan_options(commands.add_parser("plan"))
    add_scan_options(commands.add_parser("submit"), include_submit=True)
    task = commands.add_parser("task")
    task.add_argument("--run-dir", required=True)
    task.add_argument("--task-id", required=True, type=int)
    for name in ("collect", "status", "repair-low-energy"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", required=True)
    return root


def main():
    args = parser().parse_args()
    if args.command == "plan":
        spec = scan_spec(args)
        print(f"{spec['species']}: {len(spec['collision_energy_nK'])} x "
              f"{len(spec['omega_pi_MHz'])} = {spec['total_points']} points, "
              f"{spec['array_jobs']} tasks at {spec['points_per_job']} points/task")
        print(f"E={spec['collision_energy_nK'][0]:g}..{spec['collision_energy_nK'][-1]:g} nK logarithmic; "
              f"Omega_pi={spec['omega_pi_MHz'][0]:g}..{spec['omega_pi_MHz'][-1]:g} MHz")
        print("lasers:", spec["lasers"])
        return 0
    if args.command == "submit":
        return submit(args)
    if args.command == "task":
        return run_task(args)
    if args.command == "collect":
        return collect(args.run_dir)
    if args.command == "repair-low-energy":
        return repair_low_energy_manifest(args.run_dir)
    show_status(args.run_dir)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
