"""Fit a small Gaussian-process surrogate to a collected 4D scan CSV.

This is a reusable form of the earlier local s-zero-sheet GP analysis. It
models one scalar observable at a time and reports predictions for candidate
coordinates supplied in another CSV. Use measured points to verify a lead.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

FIELDS = ("delta_sigma_MHz", "omega_sigma_MHz", "delta_pi_MHz", "omega_pi_MHz")
TARGETS = ("Rea", "a2", "ReInvK")


def read_csv(path: Path, target: str | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = [r for r in rows if r.get("status", "ok") == "ok" and
            all(r.get(f) not in (None, "") for f in FIELDS) and
            (target is None or r.get(target) not in (None, ""))]
    x = np.asarray([[float(r[f]) for f in FIELDS] for r in rows], dtype=float).reshape(-1, 4)
    y = None if target is None else np.asarray([float(r[target]) for r in rows], dtype=float)
    finite = np.all(np.isfinite(x), axis=1)
    if y is not None:
        finite &= np.isfinite(y)
    return x[finite], None if y is None else y[finite]


def kernel(a: np.ndarray, b: np.ndarray, params: np.ndarray) -> np.ndarray:
    amplitude = np.exp(params[0])
    lengths = np.exp(params[1:5])
    d = (a[:, None, :] - b[None, :, :]) / lengths
    return amplitude**2 * np.exp(-0.5 * np.sum(d*d, axis=2))


def fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, tuple, np.ndarray]:
    def objective(params: np.ndarray) -> float:
        noise = np.exp(params[5])
        covariance = kernel(x, x, params) + (noise**2 + 1e-8) * np.eye(len(x))
        try:
            factor = cho_factor(covariance, lower=True, check_finite=False)
            weights = cho_solve(factor, y, check_finite=False)
            return float(0.5*y@weights + np.log(np.diag(factor[0])).sum() +
                         0.5*len(x)*np.log(2*np.pi))
        except np.linalg.LinAlgError:
            return 1e100

    bounds = [(-4, 3), *[(-3, 3)]*4, (-7, 1)]
    starts = [np.log([1, *([scale]*4), noise])
              for scale, noise in ((0.5, 0.1), (1, 0.05), (2, 0.2))]
    solutions = [minimize(objective, start, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 250}) for start in starts]
    params = min(solutions, key=lambda r: r.fun).x
    covariance = kernel(x, x, params) + (np.exp(params[5])**2 + 1e-8)*np.eye(len(x))
    factor = cho_factor(covariance, lower=True, check_finite=False)
    weights = cho_solve(factor, y, check_finite=False)
    return params, factor, weights


def predict(x: np.ndarray, test: np.ndarray, params: np.ndarray,
            factor: tuple, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cross = kernel(test, x, params)
    mean = cross @ weights
    variance = np.maximum(0, np.exp(params[0])**2 -
                          np.sum(cross * cho_solve(factor, cross.T).T, axis=1))
    return mean, np.sqrt(variance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="grid4d results.csv")
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--candidates", type=Path, required=True,
                        help="CSV with the four MHz columns")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-train", type=int, default=400,
                        help="GP is cubic in training count; subsample large grids")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    x, y = read_csv(args.input, args.target)
    if len(x) < 5 or args.max_train < 5:
        raise ValueError("need at least five valid training points")
    if len(x) > args.max_train:
        ids = np.random.default_rng(args.seed).choice(len(x), args.max_train, replace=False)
        x, y = x[ids], y[ids]
    test, _ = read_csv(args.candidates)
    if len(test) == 0:
        raise ValueError("no valid candidate coordinates")
    x_center = x.mean(axis=0)
    x_scale = np.maximum(x.std(axis=0), 1e-9)
    y_center = float(y.mean())
    y_scale = max(float(y.std()), 1e-9)
    scaled_x = (x - x_center) / x_scale
    params, factor, weights = fit(scaled_x, (y - y_center) / y_scale)
    mean, std = predict(scaled_x, (test - x_center)/x_scale, params, factor, weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*FIELDS, f"predicted_{args.target}",
                                                    "predicted_std"])
        writer.writeheader()
        for coordinate, value, uncertainty in zip(test, mean, std):
            writer.writerow({**dict(zip(FIELDS, coordinate)),
                             f"predicted_{args.target}": value*y_scale+y_center,
                             "predicted_std": uncertainty*y_scale})
    print(json.dumps({"training_points": len(x), "target": args.target,
                      "length_scales_MHz": (np.exp(params[1:5])*x_scale).tolist(),
                      "noise_estimate": float(np.exp(params[5])*y_scale),
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
