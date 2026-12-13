"""Timing benchmark comparing Tikhonov and MaxEnt LDA on a 150 x 300 dataset.

Run from the repository root with::

    python scripts/benchmark_lda.py [--repeat 1]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from pyrate_ta.fit.lda import solve_lda


def make_synthetic(seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a 150-delay x 300-probe synthetic dataset with three signed components."""
    rng = np.random.default_rng(seed)
    t = np.geomspace(0.05, 1000.0, 150)
    wl = np.linspace(450.0, 750.0, 300)

    def band(centre: float, width: float = 25.0) -> np.ndarray:
        return np.exp(-4.0 * np.log(2.0) * ((wl - centre) / width) ** 2)

    das1 = band(500.0) - 0.8 * band(580.0)
    das2 = 0.6 * band(540.0) - band(640.0)
    das3 = band(560.0) + 0.5 * band(660.0)
    D = (
        np.outer(np.exp(-t / 0.8), das1)
        + np.outer(np.exp(-t / 12.0), das2)
        + np.outer(np.exp(-t / 220.0), das3)
    )
    sigma = 1e-3 * float(np.abs(D).max())
    return t, D + rng.normal(0.0, sigma, D.shape), sigma


def _time_best(fn, repeat: int):
    best_dt = float("inf")
    best_res = None
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        if dt < best_dt:
            best_dt = dt
            best_res = res
    return best_dt, best_res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1, help="Best-of-N repetitions per method")
    args = parser.parse_args(argv)

    t, D, sigma = make_synthetic()
    common = dict(points_per_decade=20, delay_range=(float(t.min()), float(t.max())))
    cases = [
        ("Tikhonov (L-curve)", lambda: solve_lda(D, t, **common)),
        ("MaxEnt (Bayesian)", lambda: solve_lda(D, t, regulariser="maxent", sigma=sigma, **common)),
        (
            "MaxEnt (Bayesian + average)",
            lambda: solve_lda(
                D, t, regulariser="maxent", sigma=sigma, maxent_average=True, **common
            ),
        ),
        (
            "MaxEnt (Bayesian + 50 bootstraps)",
            lambda: solve_lda(D, t, regulariser="maxent", sigma=sigma, n_bootstraps=50, **common),
        ),
    ]

    print(
        f"Benchmark: {D.shape[0]} delays x {D.shape[1]} probes, "
        f"points_per_decade={common['points_per_decade']}, repeat={args.repeat}"
    )
    print(f"{'Method':<34} {'Time (s)':>9} {'n_taus':>7} {'log10(str)':>11} {'chi2/N':>8}")
    print("-" * 74)
    for label, fn in cases:
        dt, res = _time_best(fn, args.repeat)
        log_str = f"{np.log10(res.alpha_opt):11.3f}"
        chi2 = f"{res.chi2_red:8.3f}" if res.chi2_red is not None else f"{'—':>8}"
        print(f"{label:<34} {dt:9.2f} {res.n_taus:7d} {log_str} {chi2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
