"""Plotting routines for Lifetime Density Analysis (LDA)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pymorgan as pm
from pymorgan import helpers as hlp

from ..results.lda_result import LDAResult
from ..settings import get_settings


def _clean_unit_token(val: object) -> str:
    return str(val or "").strip("\ufeff\u200b\u200c\u200d \t\r\n")


def _get_label_style() -> str:
    """Active PyMORGAN delimiter style: '()', '[]', or '/'."""
    try:
        return str(getattr(pm.get_settings(), "label_style", "()"))
    except Exception:
        return "()"


def _axis_label_text(lbl: str, unit: str) -> str:
    """Format label and unit string adhering to PyMORGAN delimiter style."""
    style = _get_label_style()
    if not unit:
        return lbl
    match style:
        case "[]":
            return f"{lbl} [{unit}]"
        case "/":
            return f"{lbl} / {unit}"
        case _:
            return f"{lbl} ({unit})"


def _get_probe_xlabel(result: LDAResult) -> str:
    """Format probe axis label matching parent dataset units & PyMORGAN style."""
    units = getattr(result, "units", {}) or {}
    if not units and isinstance(getattr(result, "settings", None), dict):
        units = result.settings.get("units", {})
    if isinstance(units, dict) and units:
        lbl = _clean_unit_token(units.get("unitsL_lbl") or units.get("probe_name") or "Probe")
        unit = _clean_unit_token(units.get("unitsL_ltx") or units.get("probe_unit") or "")
        return _axis_label_text(lbl, unit)
    return "Probe"


def _get_time_ylabel(result: LDAResult) -> str:
    """Format time/lifetime Y axis label matching parent dataset units & PyMORGAN style."""
    units = getattr(result, "units", {}) or {}
    if not units and isinstance(getattr(result, "settings", None), dict):
        units = result.settings.get("units", {})
    if isinstance(units, dict) and units:
        unit = _clean_unit_token(units.get("unitsT_ltx") or units.get("time_unit") or "")
        return _axis_label_text(r"Lifetime $\tau$", unit)
    return r"Lifetime $\tau$"


def _get_z_cbar_label(result: LDAResult, two_lines: bool = True) -> str:
    """Format units-aware signal label matching dataset units and PyMORGAN style."""
    units = getattr(result, "units", {}) or {}
    if not units and isinstance(getattr(result, "settings", None), dict):
        units = result.settings.get("units", {})

    units_z_lbl = _clean_unit_token(units.get("unitsZ_lbl") or units.get("signal_name") or "")
    units_z_ltx = _clean_unit_token(units.get("unitsZ_ltx") or units.get("signal_unit") or units.get("z_unit") or "")

    style = _get_label_style()
    if units_z_lbl or units_z_ltx:
        try:
            return hlp.fmtZlabel(style, units_z_lbl, units_z_ltx, twoLines=two_lines)
        except Exception:
            pass

    if units_z_lbl and units_z_ltx:
        return f"{units_z_lbl}\n({units_z_ltx})" if two_lines else f"{units_z_lbl} ({units_z_ltx})"
    return str(units_z_ltx or units_z_lbl or "mOD")


def plot_lda_map(
    result: LDAResult,
    ax: plt.Axes | tuple[plt.Axes, plt.Axes] | None = None,
    ax_int: plt.Axes | None = None,
    cmap: str | None = None,
    discrete_taus: np.ndarray | list[float] | None = None,
    discrete_tau_color: str = "#27ae60",
    title: str = "Lifetime Density Map",
    show_integrated: bool = True,
    metric: str = "dynamical_content",
    annotate_centroids: bool = True,
    asinh: bool = False,
    Asinh: bool | None = None,
    asinh_pct: float | None = None,
    n_contours: int | None = None,
    white_levels: int | None = None,
    show_lines: bool | None = None,
    line_skip: int | None = None,
    line_color: str | None = None,
    line_width: float | None = None,
    invert_sign: bool = False,
    crop_to_delays: bool = False,
):
    """Plot 2D contour map of lifetime amplitudes S(tau, probe) and integrated dynamics.

    Uses PyMORGAN's zero-centred contour styling (default ``"DkRd/Wh/DkBu"`` with 2
    white central zero bands and black contour lines every 2 levels, configurable via
    :mod:`pyrate_ta.settings`).

    Parameters
    ----------
    result : LDAResult
        The LDA result.
    ax : matplotlib.axes.Axes or tuple of (Axes, Axes), optional
        If None, creates a 2-panel figure with synced Y-axis (Map + Integrated Dynamics).
        Can also be passed as a tuple ``(ax_map, ax_int)``.
    ax_int : matplotlib.axes.Axes, optional
        Dedicated axis for the integrated dynamics panel when ``ax`` is the map axis.
    cmap : str, optional
        Colourmap specification (defaults to ``Settings.lda_cmap``, ``"DkRd/Wh/DkBu"``).
    discrete_taus : sequence of float, optional
        Discrete fit lifetimes to overlay as horizontal dashed lines.
    title : str
        Plot title.
    show_integrated : bool, default True
        Include the synced vertical panel of RMS dynamical content or absolute sum.
    metric : {"dynamical_content", "rms", "abs"}
        - ``"dynamical_content"`` / ``"rms"``: RMS dynamical content
          :math:`D_{\\mathrm{RMS}}(\\tau) = \\sqrt{\\frac{1}{N_p}\\sum_j S_j(\\tau)^2}`.
        - ``"abs"``: absolute sum :math:`A(\\tau) = \\sum_j |S_j(\\tau)|`.
    annotate_centroids : bool, default True
        Annotate detected lifetime peak centroids with their lifetime text.
    asinh, Asinh : bool, default False
        Apply arcsinh color scaling (compressing large amplitudes while keeping linear zero).
    asinh_pct : float, optional
        Linear threshold for arcsinh color scaling as percentage of vmax (defaults to settings.asinh_pct).
    n_contours : int, optional
        Number of symmetric contour bands (defaults to ``Settings.lda_n_contours``).
    white_levels : int, optional
        Number of central zero-crossing bands rendered white (defaults to ``Settings.lda_white_levels``).
    show_lines : bool, optional
        Overlay contour lines on top of the filled map (defaults to ``Settings.lda_contour_lines``).
    line_skip : int, optional
        Draw a contour line every ``line_skip`` levels outward from zero
        (defaults to ``Settings.lda_contour_skip``).
    line_color : str, optional
        Colour for overlaid contour lines (defaults to ``Settings.lda_contour_color``).
    line_width : float, optional
        Line width in points for overlaid contour lines (defaults to ``Settings.lda_contour_linewidth``).
    invert_sign : bool, default False
        Plot ``-S(tau, probe)`` instead of ``+S(tau, probe)``.
    crop_to_delays : bool, default False
        Crop the plotted lifetime axis to ``[min(t > 0), max(t)]`` and scale the colour
        map to amplitudes within that window.

    Returns
    -------
    matplotlib.axes.Axes or tuple of (Axes, Axes)
    """
    pm.apply_style()

    if Asinh is not None:
        asinh = Asinh

    pr_s = get_settings()
    if cmap is None:
        cmap = str(getattr(pr_s, "lda_cmap", "DkRd/Wh/DkBu") or "DkRd/Wh/DkBu")
    if n_contours is None:
        n_contours = int(getattr(pr_s, "lda_n_contours", 40))
    if white_levels is None:
        white_levels = int(getattr(pr_s, "lda_white_levels", 2))
    if show_lines is None:
        show_lines = bool(getattr(pr_s, "lda_contour_lines", True))
    if line_skip is None:
        line_skip = int(getattr(pr_s, "lda_contour_skip", 2))
    if line_color is None:
        line_color = str(getattr(pr_s, "lda_contour_color", "k") or "k")
    if line_width is None:
        line_width = float(getattr(pr_s, "lda_contour_linewidth", 0.5))

    tau_grid = np.asarray(result.tau_grid, dtype=float)
    probe = np.asarray(
        result.probe if result.probe is not None else np.arange(result.S_map.shape[0]),
        dtype=float,
    )
    S_raw = np.asarray(result.S_map, dtype=float)  # (Np, M)
    S_map = -S_raw if invert_sign else S_raw

    tau_lim = None
    vis_mask = np.ones(len(tau_grid), dtype=bool)
    if crop_to_delays and getattr(result, "t", None) is not None:
        t_arr = np.asarray(result.t, dtype=float)
        t_pos = t_arr[t_arr > 0]
        if t_pos.size >= 2:
            tau_lim = (float(t_pos.min()), float(t_pos.max()))
            cand = (tau_grid >= tau_lim[0] * (1.0 - 1e-9)) & (tau_grid <= tau_lim[1] * (1.0 + 1e-9))
            if np.any(cand):
                vis_mask = cand

    is_dyn_content = str(metric).lower() in ("dynamical_content", "sqrt_sq", "rms", "d")
    if is_dyn_content:
        integrated_dynamics = result.integrated_dynamics("dynamical_content")
        panel_title = r"Dynamical content, $D_{\mathrm{RMS}}(\tau)$"
        panel_xlabel = r"Dynamical content, $D_{\mathrm{RMS}}(\tau)$"
    else:
        integrated_dynamics = result.integrated_dynamics("abs")
        panel_title = "Integrated Dynamics"
        panel_xlabel = r"Integrated $\sum |S|$"

    if isinstance(ax, (tuple, list)):
        ax_map, ax_int = ax[0], ax[1]
    elif ax is not None and ax_int is not None:
        ax_map = ax
    elif ax is not None:
        ax_map = ax
        ax_int = None
    elif show_integrated:
        fig, (ax_map, ax_int) = plt.subplots(
            1, 2, figsize=(9.0, 5.5), sharey=True, gridspec_kw={"width_ratios": [3.2, 1.2]}
        )
    else:
        fig, ax_map = plt.subplots(figsize=(7, 5))
        ax_int = None

    vmax_arr = np.abs(S_map[:, vis_mask]) if np.any(vis_mask) else np.abs(S_map)
    vmax = float(np.nanmax(vmax_arr)) if vmax_arr.size else 1.0
    if vmax == 0 or np.isnan(vmax):
        vmax = 1.0

    import matplotlib.colors as mcolors

    n_bands = max(4, int(n_contours))
    if n_bands % 2 != 0:
        n_bands += 1
    n_white = max(0, min(int(white_levels), n_bands - 2))
    cm_obj, _ = hlp.CalcCMAP(cmap, n_bands, Nwhite=max(1, n_white) if n_white > 0 else 0)
    if n_white > 0:
        cm_obj = hlp.zero_center_cmap(cm_obj, n_bands, n_white)

    if asinh:
        if asinh_pct is None:
            try:
                asinh_pct = float(getattr(pm.get_settings(), "asinh_pct", 5.0))
            except Exception:
                asinh_pct = 5.0
        s_val = max(1e-9, (float(asinh_pct) / 100.0) * vmax)
        norm = mcolors.AsinhNorm(linear_width=s_val, vmin=-vmax, vmax=vmax)
        u_max = np.arcsinh(vmax / s_val)
        levels_fill = s_val * np.sinh(np.linspace(-u_max, u_max, n_bands + 1))
    else:
        norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
        levels_fill = np.linspace(-vmax, vmax, n_bands + 1)

    P, T = np.meshgrid(probe, tau_grid)
    Z_plot = np.clip(S_map.T, -vmax, vmax)

    cf = ax_map.contourf(P, T, Z_plot, levels=levels_fill, cmap=cm_obj, norm=norm, extend="neither")
    if show_lines and float(line_width) > 0:
        skip = max(1, int(line_skip))
        pos_lvls = levels_fill[levels_fill > 0]
        start_idx = max(0, (n_white // 2) - 1) if n_white > 0 else 0
        pos_lines = pos_lvls[start_idx::skip]
        if pos_lines.size > 0:
            levels_line = np.unique(np.concatenate([-pos_lines[::-1], pos_lines]))
            ax_map.contour(
                P,
                T,
                Z_plot,
                levels=levels_line,
                colors=line_color,
                linewidths=float(line_width),
                norm=norm,
            )
    ax_map.set_yscale("log")

    # Inherit parent contour plot probe X label and units
    probe_xlabel = _get_probe_xlabel(result)
    ax_map.set_xlabel(probe_xlabel)
    time_ylabel = _get_time_ylabel(result)
    ax_map.set_ylabel(time_ylabel)
    ax_map.set_title(title)

    # Units-aware colorbar label in vertical label mode (top title cbarLbl='top')
    cbar = plt.colorbar(cf, ax=ax_map, pad=0.02)
    cbar_label = _get_z_cbar_label(result, two_lines=True)
    if invert_sign:
        cbar_label = f"-{cbar_label}"
    cbar.ax.set_title(cbar_label, fontsize=10, pad=6, loc="left")

    # Integrated dynamical content vertical panel (synced Y-axis, no grid, zero line)
    if ax_int is not None:
        # Standard zero line
        ax_int.axvline(0, color="0.75", linewidth=0.75)

        ax_int.plot(integrated_dynamics, tau_grid, "-", color="#1b4f72", linewidth=1.5)
        ax_int.fill_betweenx(tau_grid, 0, integrated_dynamics, color="#aed6f1", alpha=0.35)

        # Confidence error bands (bootstrap preferred when run, else MaxEnt posterior)
        err_band = None
        err_label = None
        if not is_dyn_content:
            if getattr(result, "bootstrap_std", None) is not None:
                err_band = np.asarray(result.bootstrap_std, dtype=float)
                err_label = r"$\pm 1\sigma$ Bootstrap"
            elif getattr(result, "posterior_std", None) is not None:
                err_band = np.asarray(result.posterior_std, dtype=float)
                err_label = r"$\pm 1\sigma$ posterior"
        if err_band is not None and len(err_band) == len(tau_grid):
            ax_int.fill_betweenx(
                tau_grid,
                np.maximum(0.0, integrated_dynamics - err_band),
                integrated_dynamics + err_band,
                color="#e74c3c",
                alpha=0.3,
                label=err_label,
            )

        # Peak centroids: plot markers and annotate lifetime values only if enabled
        if annotate_centroids:
            peaks = getattr(result, "peaks", None) or []
            if not peaks:
                peaks = result.find_peaks(metric=metric)

            if peaks:
                time_unit = ""
                if isinstance(getattr(result, "units", None), dict):
                    time_unit = _clean_unit_token(
                        result.units.get("unitsT_ltx") or result.units.get("time_unit") or ""
                    )

                for pk in peaks:
                    pk_tau = float(pk["tau"])
                    if tau_lim is not None and not (tau_lim[0] <= pk_tau <= tau_lim[1]):
                        continue
                    idx_pk = int(pk.get("index", np.argmin(np.abs(tau_grid - pk_tau))))
                    pk_amp = float(integrated_dynamics[idx_pk]) if idx_pk < len(integrated_dynamics) else float(pk.get("amplitude", 0.0))

                    ax_int.plot(pk_amp, pk_tau, "r*", markersize=8, zorder=5)

                    try:
                        from pymorgan.helpers import ConvertTimeUnits
                        u_in = time_unit.strip() if time_unit else "ps"
                        if u_in in ("us", "µs", "μs", r"\mu s", r"$\mu s$"):
                            u_in = r"$\mu$s"
                        val_conv, unit_conv = ConvertTimeUnits(pk_tau, u_in)
                        lbl_text = f"{val_conv:.3g} {unit_conv}".strip()
                    except Exception:
                        lbl_text = f"{pk_tau:.3g} {time_unit}".strip() if time_unit else f"{pk_tau:.3g}"

                    ax_int.annotate(
                        lbl_text,
                        (pk_amp, pk_tau),
                        xytext=(6, 0),
                        textcoords="offset points",
                        va="center",
                        ha="left",
                        fontsize=8.5,
                        color="#900C3F",
                        fontweight="bold",
                    )

        ax_int.set_yscale("log")
        ax_int.set_xlabel(panel_xlabel, fontsize=8.5)
        ax_int.set_title(panel_title, fontsize=9.0)
        ax_int.tick_params(axis="both", labelsize=8)
        if tau_lim is not None and np.any(vis_mask):
            vis_top = float(np.nanmax(integrated_dynamics[vis_mask]))
            if err_band is not None and len(err_band) == len(tau_grid):
                vis_top = float(np.nanmax(integrated_dynamics[vis_mask] + err_band[vis_mask]))
            if vis_top > 0 and np.isfinite(vis_top):
                ax_int.set_xlim(0.0, 1.15 * vis_top)
        if err_band is not None and len(err_band) == len(tau_grid):
            ax_int.legend(loc="best", fontsize=7.5)

    # Overlay discrete lifetimes across both panels
    if discrete_taus is not None:
        for tau in discrete_taus:
            if np.isfinite(tau) and tau > 0:
                ax_map.axhline(tau, color=discrete_tau_color, linestyle="--", alpha=0.85, linewidth=1.2, zorder=4)
                if ax_int is not None:
                    ax_int.axhline(tau, color=discrete_tau_color, linestyle="--", alpha=0.85, linewidth=1.2, zorder=4)

    if tau_lim is not None:
        ax_map.set_ylim(tau_lim)
        if ax_int is not None:
            ax_int.set_ylim(tau_lim)

    if ax_int is not None:
        return ax_map, ax_int
    return ax_map


def plot_lda_offset(
    result: LDAResult,
    ax: plt.Axes | None = None,
    *,
    invert_sign: bool = False,
    title: str = r"Constant Offset Spectrum $a_0$",
):
    """Plot the fitted infinite-lifetime constant offset spectrum ``a0(probe)``.

    Parameters
    ----------
    result : LDAResult
        LDA result obtained with ``constant_offset=True``.
    ax : matplotlib.axes.Axes, optional
        Existing axis to draw into; creates a new figure when omitted.
    invert_sign : bool, default False
        Plot ``-a0(probe)`` instead of ``+a0(probe)``.
    title : str
        Axes title.
    """
    offset = getattr(result, "offset_spectrum", None)
    if offset is None:
        raise ValueError("LDAResult does not carry a constant offset spectrum (constant_offset=False)")

    pm.apply_style()
    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 4.2))

    y = np.asarray(offset, dtype=float)
    if invert_sign:
        y = -y
    probe = np.asarray(result.probe if result.probe is not None else np.arange(len(y)), dtype=float)

    ax.axhline(0.0, color="0.75", linewidth=0.75)
    ax.plot(probe, y, "-", color="#1b4f72", linewidth=1.5)
    ax.set_xlabel(_get_probe_xlabel(result))
    ylabel = _get_z_cbar_label(result, two_lines=False)
    if invert_sign:
        ylabel = f"-{ylabel}"
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax


def plot_l_curve(
    result: LDAResult,
    ax: plt.Axes | None = None,
    title: str = "L-Curve Corner Detection",
):
    """Plot the L-curve (log residual vs log solution norm) and corner choice.

    Parameters
    ----------
    result : LDAResult
        The LDA result.
    ax : matplotlib.axes.Axes, optional
    title : str

    Returns
    -------
    matplotlib.axes.Axes
    """
    pm.apply_style()

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))

    if result.l_curve_points is None:
        ax.text(0.5, 0.5, "No L-curve points", ha="center", va="center")
        return ax

    pts = result.l_curve_points
    log_res, log_norm = pts[:, 0], pts[:, 1]

    # Zero lines if spanning 0
    if np.min(log_res) <= 0 <= np.max(log_res):
        ax.axvline(0, color="0.75", linewidth=0.75)
    if np.min(log_norm) <= 0 <= np.max(log_norm):
        ax.axhline(0, color="0.75", linewidth=0.75)

    maxent = getattr(result, "regulariser", "tikhonov") == "maxent"
    scan_lbl = r"$\lambda$ scan" if maxent else r"$\alpha$ scan"
    ax.plot(log_res, log_norm, "o-", color="#1b4f72", markersize=4, linewidth=1.2, label=scan_lbl)

    # Highlight chosen alpha using Matplotlib TeX math syntax
    idx = int(np.argmin(np.abs(result.alphas - result.alpha_opt))) if result.alphas is not None else 0
    opt_lbl = (
        rf"Optimal $\log_{{10}}\lambda = {np.log10(result.alpha_opt):.3g}$"
        if maxent
        else rf"Optimal $\alpha = {result.alpha_opt:.3g}$"
    )
    ax.plot(log_res[idx], log_norm[idx], "r*", markersize=10, label=opt_lbl)

    if maxent:
        ax.set_xlabel(r"$\log_{10} \chi^2$")
        ax.set_ylabel(r"$\log_{10} (-S)$")
        if title == "L-Curve Corner Detection":
            title = "L-Curve (MaxEnt)"
    else:
        ax.set_xlabel(r"$\log_{10} \|\mathbf{D} - \mathbf{C} \mathbf{S}^T\|_F$")
        ax.set_ylabel(r"$\log_{10} \|\mathbf{L} \mathbf{S}^T\|_F$")
    ax.set_title(title)
    ax.legend(loc="best")

    return ax


def plot_evidence(
    result: LDAResult,
    ax: plt.Axes | None = None,
    title: str = "Regularisation strength (MaxEnt)",
):
    """Plot the Bayesian log-posterior and the GCV curve of a MaxEnt LDA against ``log10(lambda)``.

    The posterior is shown relative to its maximum (``log p - log p_max``); the GCV score is
    normalised to its minimum.  The chosen strength is marked.

    Returns
    -------
    matplotlib.axes.Axes
    """
    pm.apply_style()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    if result.alphas is None or result.log_evidence is None:
        ax.text(0.5, 0.5, "No scan available", ha="center", va="center")
        return ax

    loglam = np.log10(result.alphas)
    rel = result.log_evidence - np.max(result.log_evidence)
    ax.plot(loglam, rel, "o-", color="#1b4f72", markersize=3.5, linewidth=1.2)
    ax.set_ylim(-40.0, 2.0)
    near = loglam[rel > -400.0]
    if near.size:
        ax.set_xlim(near.min() - 0.3, near.max() + 0.3)
    ax.set_xlabel(r"$\log_{10}\lambda$")
    ax.set_ylabel(r"$\log p(\lambda|D) - \log p_{\max}$")
    ax.axvline(np.log10(result.alpha_opt), color="r", linestyle="--", linewidth=1.0, label=rf"chosen ({result.alpha_method})")
    if result.gcv_scores is not None:
        ax2 = ax.twinx()
        g = np.asarray(result.gcv_scores, dtype=float)
        ax2.plot(loglam, g / np.min(g), "s-", color="#c0392b", markersize=3, linewidth=0.9, alpha=0.8)
        ax2.set_ylabel("GCV / GCV$_{\\min}$")
        vis = (rel > -400.0) if near.size else np.ones_like(rel, dtype=bool)
        top = float(np.max(g[vis] / np.min(g))) if np.any(vis) else 1e3
        ax2.set_ylim(0.9, max(1.5, 1.2 * top))
    ax.set_title(title)
    ax.legend(loc="upper right")
    return ax
