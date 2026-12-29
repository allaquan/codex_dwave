# Project guide for a cluster or VM agent

Read `README.md` first. Use Python 3.11 and the repo-local `.venv` created by
`python3 -m venv .venv`; do not use Conda. Install `requirements.txt` from the
repo root. The package installed from `official/` is the source of the coupled
scattering solver. Keep `official/` as a separate upstream snapshot; put new
search drivers and analysis beside this file.

Use `grid4d.py plan` to create a manifest, then `grid4d.py task` on Slurm array
workers, and `grid4d.py collect` for CSV. Store runs on scratch outside Git.
Each run hashes the solver and driver code; finish or restart a run before
changing those files. The `explore` profile matches previous quick scans; use
`validate` to check promising points with conservative propagation.

`Rea` is the real s-wave scattering length in a0. `a2` is the signed real fifth
root of `-K/k^5`, in a0, for d,+2. `ReInvK` is a pole diagnostic, not a proof of
a true divergence by itself. Confirm a candidate with a fine bracket, opposite
signs, neighboring points, and propagation/match-radius convergence. No
computed result is implied by the sample commands in the README.
