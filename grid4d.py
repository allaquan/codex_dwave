"""Plan, run, and collect a resumable 4D microwave grid."""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
from decimal import Decimal
import hashlib
import itertools
import json
import math
from pathlib import Path
import tempfile
import time
import traceback

FIELDS = ("delta_sigma_MHz", "omega_sigma_MHz", "delta_pi_MHz", "omega_pi_MHz")
SOURCE = ("grid4d.py", "scattering_point.py")


def axis(spec: str) -> list[float]:
    parts = spec.split(":")
    if len(parts) == 1:
        values = [Decimal(parts[0])]
    elif len(parts) == 3:
        start, stop, step = map(Decimal, parts)
        if step <= 0 or stop < start or (stop - start) % step != 0:
            raise ValueError(f"axis must be start:stop:positive-step with an exact endpoint: {spec}")
        values = [start + i * step for i in range(int((stop - start) / step) + 1)]
    else:
        raise ValueError(f"axis must be a value or start:stop:step: {spec}")
    if not all(v.is_finite() for v in values):
        raise ValueError("axis values must be finite")
    return list(map(float, values))


def code_hash() -> str:
    digest = hashlib.sha256()
    here = Path(__file__).resolve().parent
    files = [here / name for name in SOURCE] + sorted((here / "molecule_scattering").glob("*.py"))
    for file in files:
        digest.update(file.relative_to(here).as_posix().encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".tmp-",
                                     suffix=".json", delete=False) as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")
        tmp = Path(output.name)
    os.replace(tmp, path)


def manifest_path(run_dir: Path) -> Path:
    return run_dir / "manifest.json"


def load(run_dir: Path) -> dict:
    manifest = json.loads(manifest_path(run_dir).read_text())
    if manifest["code_sha256"] != code_hash():
        raise ValueError("source code changed since plan; use the original checkout or create a new plan")
    return manifest


def coordinates(manifest: dict, index: int) -> dict:
    axes = [manifest["axes"][field] for field in FIELDS]
    indices = []
    for values in reversed(axes):
        index, remainder = divmod(index, len(values))
        indices.append(remainder)
    return {field: values[i] for field, values, i in zip(FIELDS, axes, reversed(indices))}


def point_path(run_dir: Path, index: int) -> Path:
    return run_dir / "points" / f"p{index:08d}.json"


def plan(args: argparse.Namespace) -> None:
    axes = {field: axis(getattr(args, field)) for field in FIELDS}
    total = math.prod(len(a) for a in axes.values())
    if args.energy <= 0 or args.points_per_task < 1:
        raise ValueError("energy and points per task must be positive")
    if total > 10_000_000:
        raise ValueError("grid exceeds 10 million points; make smaller runs")
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path(run_dir).exists():
        raise FileExistsError(f"manifest already exists: {manifest_path(run_dir)}")
    manifest = dict(schema_version=1, species=args.species, energy_nK=args.energy,
                    profile=args.profile, sector=args.sector, axes=axes,
                    points_per_task=args.points_per_task, total_points=total,
                    array_tasks=math.ceil(total / args.points_per_task),
                    code_sha256=code_hash())
    atomic_json(manifest_path(run_dir), manifest)
    print(f"Run: {run_dir}\nGrid: {' x '.join(str(len(a)) for a in axes.values())} = {total} points")
    print(f"Tasks: {manifest['array_tasks']} (IDs 0..{manifest['array_tasks'] - 1})")


def task(args: argparse.Namespace) -> None:
    from scattering_point import calculate
    run_dir = Path(args.run_dir).expanduser().resolve()
    manifest = load(run_dir)
    task_id = args.task_id
    if not 0 <= task_id < manifest["array_tasks"]:
        raise ValueError("task id outside array range")
    first = task_id * manifest["points_per_task"]
    last = min(first + manifest["points_per_task"], manifest["total_points"])
    failures = 0
    for index in range(first, last):
        path = point_path(run_dir, index)
        if path.exists():
            try:
                saved = json.loads(path.read_text())
                if saved["code_sha256"] == manifest["code_sha256"] and saved["status"] == "ok":
                    continue
            except (ValueError, KeyError):
                pass
        controls = coordinates(manifest, index)
        start = time.monotonic()
        try:
            row = calculate(species=manifest["species"], energy_nK=manifest["energy_nK"],
                            profile=manifest["profile"], sector=manifest["sector"], **controls)
            row.update(index=index, status="ok", code_sha256=manifest["code_sha256"])
        except Exception as error:
            failures += 1
            row = dict(index=index, status="error", energy_nK=manifest["energy_nK"],
                       **controls, code_sha256=manifest["code_sha256"],
                       error=str(error), traceback=traceback.format_exc(),
                       seconds=time.monotonic() - start)
        atomic_json(path, row)
        print(f"{index}: {row['status']}", flush=True)
    if failures:
        raise RuntimeError(f"task {task_id}: {failures} point(s) failed")


def collect(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).expanduser().resolve()
    manifest = load(run_dir)
    rows = []
    for index in range(manifest["total_points"]):
        path = point_path(run_dir, index)
        if path.exists():
            row = json.loads(path.read_text())
            if row.get("code_sha256") != manifest["code_sha256"]:
                raise ValueError(f"source hash mismatch: {path}")
            row.pop("traceback", None)
            rows.append(row)
    keys = ["index", "status", "species", "energy_nK", *FIELDS, "profile", "sector",
            "Rea", "Ima", "a2", "ReK", "ImK", "ReInvK", "s_match_error",
            "d_match_error", "seconds", "error", "code_sha256"]
    with (run_dir / "results.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    good = sum(row["status"] == "ok" for row in rows)
    print(f"Collected {good} successful, {len(rows)-good} failed, "
          f"{manifest['total_points']-len(rows)} missing into {run_dir / 'results.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--species", choices=("KAg", "NaCs"), default="KAg")
    p.add_argument("--energy", type=float, required=True, help="nK")
    for name in FIELDS:
        p.add_argument("--" + name.replace("_MHz", "").replace("_", "-"),
                       dest=name, required=True, help="MHz: value or start:stop:step")
    p.add_argument("--profile", choices=("explore", "validate"), default="explore")
    p.add_argument("--sector", choices=("s", "d", "both"), default="both")
    p.add_argument("--points-per-task", type=int, default=5)
    t = commands.add_parser("task")
    t.add_argument("--run-dir", required=True)
    t.add_argument("--task-id", type=int, required=True)
    c = commands.add_parser("collect")
    c.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    {"plan": plan, "task": task, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
