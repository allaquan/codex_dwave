# Double-microwave energy/Omega-pi scan on Slurm

This folder is uploaded as one unit. The default scan uses the selected
species-specific resonance parameters and varies:

- collision energy: 80 logarithmic points from `0.01` to `4000 nK`;
- pi-drive Rabi frequency: center `+-2 MHz` in `0.1 MHz` steps (41 points);
- 3,280 points total, five points per Slurm task, 656 array tasks;
- eight-hour wall time, one CPU and 4 GB per array task.

NaCs defaults are `(Delta_sigma,Omega_sigma,Delta_pi,Omega_pi_center) =
(4.0,24.2,26.0,11.0) MHz`. KAg defaults are
`(4.0,6.0,54.0,11.0) MHz`.

By default, every point uses the even sector `L=(0,2,4,6)` and
`M=-2,-1,0,+1,+2`. Add `--parity odd` for `L=(1,3,5)` and
`M=-3,-2,-1,0,+1,+2,+3`; this saves the three p-wave and seven f-wave
entrance observables. Both modes use Floquet `ncut=3`, capture at `20 a0`, full coupled propagation to
`60000 a0`, and matches at `8/16 million a0`. The grid uses the conservative
`phase_step=0.15`, `max_step=4 a0` settings. The already validated lossless
propagator check is omitted per point because it does not change an observable.

## Upload

On the local Mac:

```bash
cd /Users/allanhuang/Documents/Research_reformat/d_wave/cluster_code/double_mw
ssh ahuang38@sockeye.arc.ubc.ca 'mkdir -p /scratch/st-rkrems-1/ahuang38/dwave/double_mw'
scp -r uploaded_files ahuang38@sockeye.arc.ubc.ca:/scratch/st-rkrems-1/ahuang38/dwave/double_mw/
```

## Submit

On Sockeye:

```bash
cd /scratch/st-rkrems-1/ahuang38/dwave/double_mw/uploaded_files
source /scratch/st-rkrems-1/ahuang38/dwave/.venv/bin/activate

python3 scan.py plan --species NaCs
bash run_scan.sh --species NaCs --account st-rkrems-1
```

For KAg:

```bash
python3 scan.py plan --species KAg
bash run_scan.sh --species KAg --account st-rkrems-1
```

For a separate odd-wave KAg scan:

```bash
python3 scan.py plan --species KAg --parity odd
bash run_scan.sh --species KAg --parity odd --account st-rkrems-1
```

Each scan stores its parity in the manifest. The even and odd scans are
independent calculations; do not add their saved cross sections blindly when
predicting a spin-resolved two-component experiment. This code treats
hyperfine spin as a spectator and uses the symmetric rotational pair basis.

The submission prints the unique run directory and the array and collector job
IDs. There is no launcher-side concurrency cap; Slurm controls how many array
tasks run simultaneously.

## Saved data

Each run has its own directory under `../save/scans/`, preventing overwrites.
Every grid point is written atomically to `points/pXXXXXX.npz`; array tasks
never write the same checkpoint. The dependent collector creates
`results.npz`, with axes ordered as `[collision-energy row, Omega-pi column]`.

`results.npz` contains heatmap-ready complex `K_s`, `K_d_diagonal`, full
`K_d`, full entrance-manifold `S` and `K`, Wigner and dipolar d-wave
quantities, fifth-root diagnostics, elastic cross sections and rates, total
removal, short-range capture and Floquet-inelastic probabilities, matching
errors, channel metadata, status/error grids and the full run manifest.

For `--parity odd`, `results.npz` instead contains `K_p`, `K_f`, their
diagonals, `A_p_dipolar_bohr`, `A_f_dipolar_bohr`, and ten p/f entrance
cross sections, rates, and removal probabilities ordered as
`p-1,p0,p+1,f-3,...,f+3`. It also retains full `S`, `K`, and channel metadata.
The `A_p/f_dipolar` fields are finite-energy `-K/k` diagnostics, not standard
short-range Wigner scattering volumes.
The saved cross sections and rates retain the package's `2*pi/k^2` exchange
normalization for a parity-resolved channel. They are diagnostics for the
separate blocks; a physical alpha+beta spin-mixture rate requires combining
even and odd amplitudes with the proper distinguishable-state normalization.

Status and resume:

```bash
python3 scan.py status --run-dir ../save/scans/NaCs_RUN_ID
bash run_scan.sh --resume ../save/scans/NaCs_RUN_ID --account st-rkrems-1
```

Manual collection, if needed:

```bash
python3 scan.py collect --run-dir ../save/scans/NaCs_RUN_ID
```

### Resuming a scan created with the original low-energy cutoff

The first version used `open_tolerance=1e-15 Eh`, which incorrectly treated
positive entrance energies below about `0.316 nK` as closed. This affected
exactly the first 13 energy rows (`13 x 41 = 533` points). After uploading the
corrected `scan.py`, migrate an existing run once and then resume it:

```bash
python3 scan.py repair-low-energy --run-dir ../save/scans/NaCs_RUN_ID
bash run_scan.sh --resume ../save/scans/NaCs_RUN_ID --account st-rkrems-1
```

The migration preserves all completed checkpoint hashes and only changes the
open-channel classification used by missing points.

Download the final file using the exact path printed during submission:

```bash
scp ahuang38@sockeye.arc.ubc.ca:/scratch/st-rkrems-1/ahuang38/dwave/double_mw/save/scans/NaCs_RUN_ID/results.npz ~/Downloads/
```
