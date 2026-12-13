"""Compare Tikhonov and sign-unrestricted MaxEnt LDA on a dataset or synthetic data.

Run from the repository root with::

    python examples/lda_maxent.py [path/to/dataset.pdat] [--out lda_maxent_out] [--nef 2.0] [--points-per-decade 20]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def _synthetic_lk06(seed: int = 0):
    """Build a synthetic two-exponential signed dataset after Lorenz-Fonfria & Kandori (2006)."""
    import pymorgan as pm

    rng = np.random.default_rng(seed)
    t = np.geomspace(0.004, 25.0, 39)
    ch = np.linspace(1.0, 100.0, 40)

    def band(centre: float, width: float = 20.0) -> np.ndarray:
        return np.exp(-4.0 * np.log(2.0) * ((ch - centre) / width) ** 2) / (width * 1.064)

    D = np.outer(np.exp(-t / 1.0), band(35.0) - band(65.0)) + np.outer(
        np.exp(-t / 5.62), band(35.0) + band(65.0)
    )
    sigma = 1e-3 * float(np.abs(D).max())
    Dn = D + rng.normal(0.0, sigma, D.shape)
    return pm.Dataset1D(Dn[:, :, None], t, ch, {"unitsT_ltx": "ps", "unitsL_ltx": "ch"})


def _fmt_peaks(peaks: list[dict]) -> str:
    if not peaks:
        return "none"
    return ", ".join(f"{p['tau']:.3g} (A={p['amplitude']:.3g})" for p in peaks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "path", nargs="?", help="dataset to analyse (defaults to synthetic LK06 data)"
    )
    parser.add_argument(
        "--out", default="./lda_maxent_out", help="output directory (default: ./lda_maxent_out)"
    )
    parser.add_argument(
        "--nef", type=float, default=2.0, help="MaxEnt NEF prior factor (default: 2.0)"
    )
    parser.add_argument(
        "--points-per-decade",
        type=float,
        default=20.0,
        help="lifetime grid points per decade (default: 20)",
    )
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pymorgan as pm

    from pyrate_ta.fit.lda import solve_lda
    from pyrate_ta.io import export_lda_results
    from pyrate_ta.plot.lda import plot_evidence, plot_l_curve, plot_lda_map

    if args.path:
        src = Path(args.path)
        if not src.is_file():
            print(f"No such file: {src}", file=sys.stderr)
            return 2
        dataset = pm.load_1D(str(src))
        print(f"Loaded {src.name}: {dataset!r}")
        extra = {}
    else:
        dataset = _synthetic_lk06()
        t = dataset.delays
        extra = {"delay_range": (float(t.min()), float(t.max()))}
        print("Using built-in synthetic LK06-like dataset (tau = 1.0, 5.62).")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    res_tik = solve_lda(dataset, points_per_decade=args.points_per_decade, find_peaks=True, **extra)
    dt_tik = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_me = solve_lda(
        dataset,
        points_per_decade=args.points_per_decade,
        regulariser="maxent",
        nef=args.nef,
        find_peaks=True,
        **extra,
    )
    dt_me = time.perf_counter() - t0

    print(f"[Tikhonov] ({dt_tik:.2f} s) {res_tik.summary()}")
    print(f"  Peaks: {_fmt_peaks(res_tik.peaks)}")
    print(f"[MaxEnt]   ({dt_me:.2f} s) {res_me.summary()}")
    print(f"  Peaks: {_fmt_peaks(res_me.peaks)}")

    pm.apply_style()
    for tag, res in (("tikhonov", res_tik), ("maxent", res_me)):
        ax = plot_lda_map(res, annotate_centroids=True)
        fig = (ax[0] if isinstance(ax, tuple) else ax).figure
        fig.tight_layout()
        fig.savefig(out_dir / f"lda_{tag}_map.png", dpi=130)
        plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_l_curve(res_me, ax=ax1)
    plot_evidence(res_me, ax=ax2)
    fig.tight_layout()
    fig.savefig(out_dir / "lda_maxent_diagnostics.png", dpi=130)
    plt.close(fig)

    exported = export_lda_results(res_me, out_dir)
    print(f"Saved plots and MaxEnt export bundle to {out_dir} (map: {exported.map_pdat.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
