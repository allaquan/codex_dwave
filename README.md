# Double-microwave scattering on a cluster

This repository packages the coupled NaCs/KAg solver and the search workflow
for simultaneous small real s-wave scattering length and a d-wave resonance.
The four controls are ordered `(Delta_sigma, Omega_sigma, Delta_pi, Omega_pi)`
in MHz. Collision energy is specified in nK.

## Files

| Path | Purpose |
| --- | --- |
| `official/` | Separate snapshot of the original coupled solver and its existing 2D energy/Omega-pi Slurm scanner. |
| `official/molecule_scattering/` | Basis, interaction model, radial propagation, matching, observables, adiabats, and bound-state routines. |
| `scattering_point.py` | Focused KAg/NaCs calculation of s (M=0) and d,+2 (M=2) entrance observables at one 4D setting. |
| `grid4d.py` | Deterministic four-control Cartesian grid; manifest, restartable tasks, CSV collection. |
| `grid_task.sh` | Slurm array worker for the 4D grid. |
| `gp_surrogate.py` | Local GP fit to a grid CSV for `Rea`, `a2`, or `ReInvK`; predicts a supplied list of candidate settings. |
| `requirements.txt` | Python 3.11 environment including the editable solver package. |
| `AGENTS.md` | Short handoff instructions for an agent working on a VM. |

The original scanner is in `official/scan.py`; its scripts and original README
remain in that folder. It scans energy and Omega-pi with the other three
controls fixed. Use `grid4d.py` for the new four-control search.

## Clone and install on a VM or cluster login node

Use Python **3.11** and Git. No Conda is needed.

```bash
git clone https://github.com/allaquan/codex_dwave.git
cd codex_dwave
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import numpy, scipy, sympy, molecule_scattering; print("environment OK")'
```

If the cluster uses a Python module, load its Python 3.11 module before making
the venv. Create the venv on a filesystem visible to compute nodes. It may be
better to create it on scratch and invoke that Python explicitly if your
cluster does not share the login-node home directory with compute nodes; in
that case submit with `--export=ALL,PYTHON=/scratch/PATH/.venv/bin/python`.
The required Python packages are
NumPy, SciPy, SymPy, and the editable solver under `official/`.

## One point

```bash
.venv/bin/python scattering_point.py \
  --species KAg --energy 0.001 \
  --delta-sigma 0.5 --omega-sigma 6 \
  --delta-pi 54 --omega-pi 23 --sector both
```

This prints a JSON record. `Rea` and `Ima` are the s-wave complex scattering
length components in `a0`. `a2` is

```text
sign(Re[-K_d,+2/k^5]) * |Re[-K_d,+2/k^5]|^(1/5)
```

in `a0`. `ReInvK` is `Re(1/K_d,+2)` and is useful for locating a pole. Check
the sign change and local line shape with fine spacing: a small `ReInvK` at a
single point does not establish a pole. The default `explore` profile uses the
same fast propagation settings as earlier local scans. Repeat promising points
with `--profile validate`, which uses the solver's conservative step settings.
The match-radius errors are printed in both profiles.

## Plan a four-dimensional grid

An axis is one MHz value or `start:stop:step` with both endpoints included.
For example, this small illustration has `3 x 3 x 3 x 3 = 81` points:

```bash
.venv/bin/python grid4d.py plan --run-dir "$PWD/runs/example" \
  --species KAg --energy 0.001 --profile explore --sector both \
  --delta-sigma 0.4:0.6:0.1 --omega-sigma 5.9:6.1:0.1 \
  --delta-pi 53.9:54.1:0.1 --omega-pi 22.9:23.1:0.1 \
  --points-per-task 5
```

This creates only a manifest; it does **not** calculate scattering. The printed
array IDs for this example are `0..16`. The last control varies fastest. A
real resonance can be much narrower than `0.1 MHz`; a coarse grid screens a
region and a separate fine grid must follow an identified candidate. Do not
interpret a missed grid point as absence of a resonance.

Run one task locally or use a Slurm array:

```bash
.venv/bin/python grid4d.py task --run-dir "$PWD/runs/example" --task-id 0
sbatch --array=0-16%10 --cpus-per-task=1 --mem=4G --time=08:00:00 \
  grid_task.sh "$PWD/runs/example"
```

Add your cluster's `--account` and `--partition` flags if required. Choose the
array range from the **actual** plan output. Each task writes one atomic JSON
checkpoint per point to `runs/example/points/`. Rerunning a task skips
successful points. Set one BLAS thread per Slurm task to avoid oversubscription.
Use scratch for production run directories, for example
`--run-dir /scratch/YOUR_ACCOUNT/dwave/run001`.

After the array completes:

```bash
.venv/bin/python grid4d.py collect --run-dir "$PWD/runs/example"
```

`results.csv` contains the four settings, energy, `Rea`, `Ima`, `a2`, `ReInvK`,
matching errors, status, and time. Collection reports completed, failed, and
missing points. `manifest.json` records the axes, profile, species, task size,
and a source hash. A task refuses to run after the solver or grid driver has
changed since planning, so a scan cannot silently mix code versions.

## GP analysis

Create a `candidates.csv` with the four exact column names in the table above
(see the header of `results.csv`). Fit one observable at a time:

```bash
.venv/bin/python gp_surrogate.py \
  --input runs/example/results.csv --target Rea \
  --candidates candidates.csv --output runs/example/predicted_Rea.csv
```

Run again with `--target ReInvK` or `--target a2` to model the d-wave response.
The GP is a local smooth surrogate with four independent length scales. It is
not reliable across a very narrow pole or a discontinuity. Use predictions to
select calculation points, then confirm them with the actual solver. Training
is capped at 400 points by default because exact GP fitting scales cubically;
change `--max-train` or divide a large grid into local neighborhoods.

## Reproducing the previous local workflow

The focused point formula and `explore` profile reproduce the calculations
previously made by `work/follow_paper_pole_energy.py`; this repo removes that
script's hard-coded local path and shared JSONL cache. Previous `sphere_scan.py`
and `analyze_szero_sheet_gp.py` were specific to earlier waypoints and remain
in the local research workspace. This repo contains the reusable solver, grid,
and GP equivalents needed for a cluster calculation. No earlier result files
are included; they are data, not source code.
