"""TRIR ground-state bleach (GSB) fit-in-action example.

Demonstrates the physically consistent GSB recovery pipeline on:
  1. Synthetic metal-carbonyl nu(CO) TRIR with known ground truth:
     - In-fit GSB-constrained Target analysis (``constrain_esa_positive=True``)
     - Positivity vs. 2nd-difference smoothness when ESA overlaps GSB
     - Sequential EAS with ``shared_gs=False`` to inspect apparent GSB ratios
       (with explicit bleach-recovery caveats)
  2. Real TRIR data (``testTRIR.pdat`` if available):
     - Sequential EAS comparison (``shared_gs=True`` vs. ``shared_gs=False``)
     - Branched Target illustration using apparent GSB ratios and
       shared GSB mass conservation (``shared_gs=True``)

Run::

    uv run python examples/trir_gsb_example.py
    uv run python examples/trir_gsb_example.py --no-show --save-fig trir_gsb.png
    uv run python examples/trir_gsb_example.py --synthetic-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_TRIR_PATH = (
    Path.home() / "switchdrive" / "Ambizione UniGE" / "Scripts" / "testData" / "PDATs" / "testTRIR.pdat"
)


def _lorentzian(x: np.ndarray, x0: float, hwhm: float, amp: float = 1.0) -> np.ndarray:
    return amp / (1.0 + ((x - x0) / hwhm) ** 2)


def run_synthetic_trir_demo():
    """Build and fit synthetic metal-carbonyl nu(CO) TRIR with known ground truth."""
    import pymorgan as pm

    import pyrate_ta as pr

    rng = np.random.default_rng(12)
    t = np.concatenate([np.linspace(-2.0, 0.5, 16), np.geomspace(0.6, 2000.0, 110)])
    probe = np.linspace(1860.0, 2110.0, 126)

    # Steady-state FTIR ground-state spectrum (two sharp nu(CO) modes)
    gs = _lorentzian(probe, 2025.0, 7.0, 1.0) + _lorentzian(probe, 1920.0, 9.0, 0.75)

    # Branched target scheme: Hot -> Rel (4 ps); Rel -> T1 (30 ps, 40%) + Rel -> GS (20 ps, 60%); T1 -> GS (450 ps)
    scheme = pr.scheme_from_text(
        "Hot -> Rel : k1\n"
        "Rel -> T1  : k2\n"
        "Rel -> GS  : k3\n"
        "T1  -> GS  : k4\n"
    )
    taus_true = [4.0, 30.0, 20.0, 450.0]

    # Pure positive ESA spectra (red-shifted broad Hot, narrowed Rel, blue-shifted MLCT T1)
    esa_hot = (
        _lorentzian(probe, 1985.0, 14.0, 2.4)
        + _lorentzian(probe, 1890.0, 16.0, 1.8)
        + _lorentzian(probe, 1922.0, 18.0, 0.9)
    )
    esa_rel = _lorentzian(probe, 1995.0, 9.5, 2.9) + _lorentzian(probe, 1902.0, 10.5, 2.1)
    esa_t1 = _lorentzian(probe, 2065.0, 9.0, 3.2) + _lorentzian(probe, 1970.0, 10.0, 2.3)
    esa_true = np.column_stack([esa_hot, esa_rel, esa_t1])

    alpha_true = 4.0  # shared excitation-fraction scale in mOD
    S_diff_true = esa_true - alpha_true * gs[:, None]

    model = pr.make_model("Target", 0, scheme=scheme, irf_fwhm=0.25)
    C_true = model.concentrations(t, taus=taus_true)
    sigma = 0.02
    D = C_true @ S_diff_true.T + rng.normal(0.0, sigma, size=(t.size, probe.size))

    units = {
        "unitsT_lbl": "Delay",
        "unitsT_ltx": "ps",
        "unitsL_lbl": "Wavenumber",
        "unitsL_ltx": "cm$^{-1}$",
        "unitsZ_lbl": r"$\Delta$A",
        "unitsZ_ltx": "mOD",
    }
    ds = pm.Dataset1D(
        D[:, :, None], t, probe, units, Zstdv=np.full((*D.shape, 1), sigma)
    )

    # 1) In-fit GSB-constrained Target fit (S_ESA >= 0 inside variable projection)
    fit_tgt = pr.fit_target(
        ds,
        scheme=scheme,
        taus=[3.0, 25.0, 18.0, 350.0],
        irf_fwhm=0.25,
        use_weights=True,
        ground_state=gs,
        gs_scale=alpha_true,
        constrain_esa_positive=True,
    )
    rmse_sas = float(np.sqrt(np.mean((fit_tgt.S_abs - esa_true) ** 2)))

    # 2) Positivity vs. Smoothness on an ESA-overlapped spectrum where S_diff > 0 everywhere
    broad_esa = _lorentzian(probe, 1980.0, 52.0, 5.8) + _lorentzian(probe, 1920.0, 50.0, 4.6)
    s_overlap = (broad_esa - alpha_true * gs)[:, None]
    res_pos = pr.compute_absolute_spectra(s_overlap, gs_spectrum=gs, method="positivity")
    res_smooth = pr.compute_absolute_spectra(s_overlap, gs_spectrum=gs, method="smoothness")

    # 3) Plain 3-component Sequential fit + shared_gs=False to compute apparent GSB ratios.
    # Caveat: alpha_i / alpha_1 equals a true GS-recovery yield ONLY when you have the true
    # steady-state A_GS, 1:1 stoichiometry, and zero overlapping ESA at the GSB peak;
    # overlapping ESA or vibrational cooling biases the ratio, and excited-to-excited
    # branching cannot be determined from kinetics alone in a single dataset.
    fit_seq = pr.fit_global(
        ds,
        taus=[3.0, 10.0, 400.0],
        irf_fwhm=0.25,
        model_type="Sequential",
        use_weights=True,
    )
    res_seq_indep = pr.compute_absolute_spectra(
        fit_seq.S[:, :3], gs_spectrum=gs, shared_gs=False, method="positivity"
    )
    gsb_ratio = res_seq_indep.gs_scale / res_seq_indep.gs_scale[0]

    print("=== Part A: Synthetic Metal-Carbonyl nu(CO) TRIR ===")
    print(f"True lifetimes      : {taus_true} ps  (tau_eff(Rel)=12.0 ps, Phi_T1=0.40)")
    print(f"Target fit lifetimes: {[round(float(x), 3) for x in fit_tgt.taus]} ps")
    print(f"In-fit constrained S_abs RMSE vs true ESA: {rmse_sas:.4f} mOD")
    print(
        f"ESA-overlapped test (S_diff min = {s_overlap.min():.3f} mOD, true alpha={alpha_true:.2f}): "
        f"positivity alpha={res_pos.gs_scale:.3f}, smoothness alpha={res_smooth.gs_scale:.3f}"
    )
    print(
        f"Sequential EAS lifetimes: {[round(float(x), 3) for x in fit_seq.taus]} ps | "
        f"app. GSB ratio alpha_i/alpha_1 = {np.round(gsb_ratio, 3)} "
        "(only matches yield [1.0, 1.0, 0.4] when ESA does not overlap GSB; here biased slightly up by Hot ESA)"
    )

    return {
        "probe": probe,
        "gs": gs,
        "esa_true": esa_true,
        "fit_tgt": fit_tgt,
        "s_overlap": s_overlap[:, 0],
        "broad_esa": broad_esa,
        "res_pos": res_pos,
        "res_smooth": res_smooth,
        "alpha_true": alpha_true,
    }


def run_real_trir_demo(path: Path):
    """Run GSB recovery on real TRIR data (Sequential EAS vs. Branched Target SAS)."""
    import pymorgan as pm

    import pyrate_ta as pr

    ds = pm.load_1D(str(path), data_type="PDAT")
    ds.background_correct(tmin=-100.0, tmax=-5.0)

    fit_seq = pr.fit_global(
        ds,
        taus=[1.0, 15.0, 200.0, np.inf],
        model_type="Sequential",
        irf_fwhm=0.3,
        delay_range=(0.5, float(ds.delays.max())),
    )

    # Estimate ground-state IR absorption shape from early negative transient signal (0.55 ps)
    t_pos = np.asarray(ds.delays) >= 0.5
    early = np.asarray(ds.Z[t_pos, :, 0])[0]
    gs_est = np.maximum(0.0, -early)
    gs_est = gs_est / float(np.max(gs_est))

    S_eas = fit_seq.S[:, : fit_seq.n_kinetic]
    res_shared = pr.compute_absolute_spectra(
        S_eas, gs_spectrum=gs_est, shared_gs=True, method="positivity"
    )
    res_indep = pr.compute_absolute_spectra(
        S_eas, gs_spectrum=gs_est, shared_gs=False, method="positivity"
    )
    # Apparent GSB ratio alpha_i / alpha_1 (NOT a proven branching yield without true FTIR
    # A_GS, zero ESA overlap, and separation of vibrational cooling from GS recovery).
    gsb_ratio_real = res_indep.gs_scale / res_indep.gs_scale[0]

    # Illustrative Branched Target scheme assuming apparent GSB ratios reflect GS recovery
    # (branching ratios remain unidentifiable from kinetics alone on a single dataset).
    scheme = pr.scheme_from_text(
        "A -> B  : k1\n"
        "A -> GS : k2\n"
        "B -> C  : k3\n"
        "B -> GS : k4\n"
        "C -> D  : k5\n"
        "C -> GS : k6\n"
    )
    t1, t2, t3 = (float(x) for x in fit_seq.taus[:3])
    p12 = float(gsb_ratio_real[1] / gsb_ratio_real[0])
    p23 = float(gsb_ratio_real[2] / gsb_ratio_real[1])
    p34 = float(gsb_ratio_real[3] / gsb_ratio_real[2])
    taus_tgt = [
        t1 / p12,
        t1 / (1.0 - p12),
        t2 / p23,
        t2 / (1.0 - p23),
        t3 / p34,
        t3 / (1.0 - p34),
    ]
    alpha_shared = float(res_indep.gs_scale[0])
    fit_tgt = pr.preview_global(
        ds,
        scheme=scheme,
        taus=taus_tgt,
        irf_fwhm=0.3,
        delay_range=(0.5, float(ds.delays.max())),
    )
    res_tgt = pr.compute_absolute_spectra(
        fit_tgt.S,
        gs_spectrum=gs_est,
        gs_scale=alpha_shared,
        shared_gs=True,
        clip_negative=False,
        model_type="Target",
    )

    print(f"\n=== Part B: Real TRIR ({path.name}) ===")
    print(f"Sequential EAS lifetimes: {[round(float(x), 2) for x in fit_seq.taus]} ps")
    print(f"Shared GSB scale (alpha)     : {res_shared.gs_scale:.3f} mOD")
    print(f"Independent GSB scales (pos) : {np.round(res_indep.gs_scale, 3)} mOD")
    print(
        f"Apparent GSB ratio (a_i/a_1) : {np.round(gsb_ratio_real, 3)} "
        "(caveat: uses early-delay proxy & includes cooling/ESA overlap)"
    )
    print(
        f"Illustrative Target SAS (shared alpha={alpha_shared:.3f}, SSR={fit_tgt.statistic.value:.4f}): "
        f"min(S_abs)={np.round(res_tgt.S_abs.min(axis=0), 3)}, "
        f"max(S_abs)={np.round(res_tgt.S_abs.max(axis=0), 3)}"
    )

    return {
        "probe": fit_seq.probe,
        "gs_est": gs_est,
        "fit_seq": fit_seq,
        "res_shared": res_shared,
        "res_indep": res_indep,
        "gsb_ratio": gsb_ratio_real,
        "fit_tgt": fit_tgt,
        "res_tgt": res_tgt,
    }


def plot_summary(synth: dict, real: dict | None, save_fig: Path | None, show: bool) -> None:
    """Create a 2x3 (or 1x3 if synthetic-only) summary figure."""
    import matplotlib.pyplot as plt

    nrows = 2 if real is not None else 1
    fig, axes = plt.subplots(
        nrows, 3, figsize=(15.5, 4.6 * nrows), constrained_layout=True
    )
    if nrows == 1:
        axes = axes[None, :]

    colors = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
    sp_names = ("Hot", "Rel", "T1")

    # --- Row 0: Synthetic TRIR ---
    p_s = synth["probe"]
    gs_s = synth["gs"]
    fit_tgt_s = synth["fit_tgt"]

    ax = axes[0, 0]
    for i, lbl in enumerate(sp_names):
        ax.plot(p_s, fit_tgt_s.S[:, i], color=colors[i], lw=1.8, label=lbl)
    ax.fill_between(p_s, 0.0, -synth["alpha_true"] * gs_s, color="0.75", alpha=0.45, label=r"$-\alpha_{\mathrm{true}} A_{\mathrm{GS}}$")
    ax.axhline(0.0, color="0.35", lw=0.8)
    ax.set_title("A1. Synthetic TRIR: Differential SAS")
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
    ax.set_ylabel(r"$\Delta A$ (mOD)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[0, 1]
    for i, lbl in enumerate(sp_names):
        ax.plot(p_s, fit_tgt_s.S_abs[:, i], color=colors[i], lw=1.9, label=f"{lbl} (fit)")
        ax.plot(p_s, synth["esa_true"][:, i], color=colors[i], lw=1.2, ls="--", alpha=0.85)
    ax.axhline(0.0, color="0.35", lw=0.8)
    ax.set_title(r"A2. In-Fit Constrained $S_{\mathrm{ESA}} \geq 0$ (dashed = truth)")
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
    ax.set_ylabel(r"Abs. $\Delta A$ (mOD)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[0, 2]
    ax.plot(p_s, synth["s_overlap"], color="0.2", lw=1.5, label=r"$S_{\mathrm{diff}} > 0$ (ESA overlap)")
    ax.plot(
        p_s,
        synth["res_pos"].S_abs[:, 0],
        color="#ff7f0e",
        lw=1.5,
        ls=":",
        label=f"Positivity (α={synth['res_pos'].gs_scale:.2f})",
    )
    ax.plot(
        p_s,
        synth["res_smooth"].S_abs[:, 0],
        color="#2ca02c",
        lw=2.0,
        label=f"Smoothness (α={synth['res_smooth'].gs_scale:.2f})",
    )
    ax.plot(p_s, synth["broad_esa"], color="k", lw=1.2, ls="--", label="True ESA")
    ax.set_title(r"A3. Positivity vs. Smoothness (true $\alpha=4.0$)")
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
    ax.set_ylabel("Amplitude (mOD)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # --- Row 1: Real testTRIR.pdat ---
    if real is not None:
        p_r = real["probe"]
        fit_seq_r = real["fit_seq"]
        taus_r = fit_seq_r.taus
        eas_lbls = [
            f"EAS {i + 1} ({'inf' if not np.isfinite(tau) else f'{tau:.1f} ps'})"
            for i, tau in enumerate(taus_r)
        ]

        ax = axes[1, 0]
        for i, lbl in enumerate(eas_lbls):
            ax.plot(p_r, fit_seq_r.S[:, i], color=colors[i], lw=1.7, label=lbl)
        ax.fill_between(
            p_r,
            0.0,
            -real["res_shared"].gs_scale * real["gs_est"],
            color="0.75",
            alpha=0.45,
            label=r"$-\alpha_1 A_{\mathrm{GS}}$ (est.)",
        )
        ax.axhline(0.0, color="0.35", lw=0.8)
        ax.set_title("B1. Real TRIR: Sequential Differential EAS")
        ax.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
        ax.set_ylabel(r"$\Delta A$ (mOD)")
        ax.legend(frameon=False, fontsize=8, loc="lower left")

        ax = axes[1, 1]
        for i in range(4):
            ax.plot(
                p_r,
                real["res_indep"].S_abs[:, i],
                color=colors[i],
                lw=1.8,
                label=f"EAS {i + 1} (app. GSB={real['gsb_ratio'][i]:.2f})",
            )
        ax.plot(
            p_r,
            real["res_shared"].S_abs[:, 2],
            color=colors[2],
            lw=1.3,
            ls="--",
            alpha=0.8,
            label="EAS 3 if shared_gs=True",
        )
        ax.axhline(0.0, color="0.35", lw=0.8)
        ax.set_title(r"B2. Sequential EAS: Per-Species $\alpha_i$ vs. Shared $\alpha$")
        ax.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
        ax.set_ylabel(r"Abs. $\Delta A$ (mOD)")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")

        ax = axes[1, 2]
        fit_tgt_r = real["fit_tgt"]
        res_tgt_r = real["res_tgt"]
        for i, sp in enumerate(fit_tgt_r.species_labels()):
            ax.plot(p_r, res_tgt_r.S_abs[:, i], color=colors[i], lw=1.8, label=f"SAS {sp}")
        ax.axhline(0.0, color="0.35", lw=0.8)
        ax.set_title(r"B3. Illustrative Target SAS (shared $\alpha$, unclipped)")
        ax.set_xlabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
        ax.set_ylabel(r"Abs. $\Delta A$ (mOD)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    if save_fig is not None:
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_fig, dpi=180)
        print(f"\nFigure written to {save_fig}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--trir-path",
        type=Path,
        default=DEFAULT_TRIR_PATH,
        help="Optional real TRIR PDAT file for Part B",
    )
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Run only the synthetic metal-carbonyl TRIR demonstration",
    )
    parser.add_argument(
        "--save-fig",
        type=Path,
        default=None,
        help="Optional output path for the summary PNG figure",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip interactive matplotlib display",
    )
    args = parser.parse_args(argv)

    synth = run_synthetic_trir_demo()
    real = None
    if not args.synthetic_only and args.trir_path.is_file():
        real = run_real_trir_demo(args.trir_path)
    elif not args.synthetic_only:
        print(f"\nReal TRIR file not found at {args.trir_path}; showing synthetic demo only.")

    plot_summary(synth, real, args.save_fig, show=not args.no_show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
