"""Multi-dataset plotting helpers (side-by-side, stacked, and grid spectra views)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from .matrix import as_fit_dataset


def _format_unit_mpl(unit: str | None) -> str:
    """Format unit strings cleanly for Matplotlib subplot titles."""
    if not unit:
        return ""
    raw = str(unit).strip()
    if "^{-1}" in raw or "^-1" in raw or "⁻¹" in raw:
        base = raw.replace("$", "").replace("\\mathrm", "").replace("{", "").replace("}", "")
        base = base.replace("⁻¹", "").replace("^-1", "").strip()
        return rf"{base}$^{{-1}}$"
    return (
        raw.replace("$", "")
        .replace("\\mathrm", "")
        .replace("\\mu", "µ")
        .replace("{", "")
        .replace("}", "")
        .strip()
    )


def _normalise_layout(layout: str, m_ds: int) -> tuple[int, int, tuple[float, float]]:
    """Map user layout string to ``(nrows, ncols, default_figsize)``."""
    tok = str(layout or "horizontal").strip().lower().replace("_", "-")
    if tok in {"horizontal", "side-by-side", "row", "1xm"}:
        return 1, m_ds, (max(4.8 * m_ds, 5.8), 4.3)
    if tok in {"vertical", "stacked", "column", "mx1"}:
        return m_ds, 1, (7.4, max(2.8 * m_ds, 4.2))
    if tok in {"grid", "auto"}:
        if m_ds <= 2:
            return 1, m_ds, (max(4.8 * m_ds, 5.8), 4.3)
        nrows = math.ceil(m_ds / 2)
        return nrows, 2, (9.6, 3.4 * nrows)
    raise ValueError(f"layout must be 'horizontal', 'vertical', or 'grid', got {layout!r}")


def _resolve_sequence_arg(arg: Any, m_ds: int) -> list[Any]:
    """Broadcast ``None`` or a scalar dataset/array cleanly across ``m_ds`` datasets."""
    if arg is None:
        return [None] * m_ds
    if isinstance(arg, (list, tuple)):
        seq = list(arg)
        if len(seq) < m_ds:
            seq.extend([None] * (m_ds - len(seq)))
        return seq[:m_ds]
    return [arg] * m_ds


def _build_sub_dataset(sub: Any, ds_item: Any) -> Any:
    """Build a unit-preserving :class:`pymorgan.Dataset1D` for one joint sub-fit."""
    import pymorgan as pm

    st = getattr(sub, "settings", None)
    if not isinstance(st, dict):
        st = getattr(sub, "meta", {}).get("settings", {}) if isinstance(getattr(sub, "meta", None), dict) else {}
        st = st if isinstance(st, dict) else {}

    units = dict(getattr(ds_item, "units", {}) or {}) if ds_item is not None else {}
    if st.get("time_unit"):
        units["unitsT_ltx"] = st["time_unit"]
    if st.get("probe_unit") and not units.get("unitsL_ltx"):
        units["unitsL_ltx"] = st["probe_unit"]
    if st.get("probe_label") and not units.get("unitsL_lbl"):
        units["unitsL_lbl"] = st["probe_label"]
    if st.get("signal_unit") and not units.get("unitsZ_ltx"):
        units["unitsZ_ltx"] = st["signal_unit"]

    t_vec = np.asarray(getattr(sub, "t", []), dtype=float).ravel()
    S_mat = np.atleast_2d(np.asarray(sub.S, dtype=float))
    probe = getattr(sub, "probe", None)
    if probe is not None:
        p_vec = np.asarray(probe, dtype=float).ravel()
    elif ds_item is not None and getattr(ds_item, "probe", None) is not None and len(ds_item.probe) == S_mat.shape[0]:
        p_vec = np.asarray(ds_item.probe, dtype=float).ravel()
    else:
        p_vec = np.arange(S_mat.shape[0], dtype=float)

    C_mat = getattr(sub, "C", None)
    R_mat = getattr(sub, "R", None)
    if C_mat is not None:
        surf = np.asarray(C_mat, dtype=float) @ S_mat.T
        if R_mat is not None and np.shape(R_mat) == surf.shape:
            surf = surf + np.asarray(R_mat, dtype=float)
    elif ds_item is not None and getattr(ds_item, "Z", None) is not None:
        Z = np.asarray(ds_item.Z, dtype=float)
        surf = Z[:, :, 0] if Z.ndim == 3 else Z
        if surf.shape != (t_vec.size, p_vec.size):
            surf = np.zeros((max(t_vec.size, 1), max(p_vec.size, 1)), dtype=float)
    else:
        surf = np.zeros((max(t_vec.size, 1), max(p_vec.size, 1)), dtype=float)
        if t_vec.size == 0:
            t_vec = np.arange(surf.shape[0], dtype=float)

    src = getattr(sub, "source", None) or (getattr(ds_item, "source", None) if ds_item is not None else None)
    ds_wrap = pm.Dataset1D(surf[:, :, None], t_vec, p_vec, units, source=src)
    return as_fit_dataset(sub, ds_wrap)


def plot_joint_spectra(
    fit: Any,
    datasets: Any = None,
    *,
    layout: str = "horizontal",
    sharey: bool = False,
    single_legend: bool = True,
    recover_gsb: bool = False,
    gs_spectra: Any = None,
    em_spectra: Any = None,
    gs_scale: float | str = "auto",
    em_scale: float | np.ndarray | str = "auto",
    gs_method: str = "positivity",
    apply_se_correction: bool = True,
    clip_negative: bool = False,
    allow_das: bool = False,
    ax: Any = None,
    fig: Any = None,
    figsize: tuple[float, float] | None = None,
    titles: Sequence[str] | bool = True,
    **plot_kwargs,
) -> tuple[Any, ...]:
    """Plot species-associated spectra (DAS/EAS/SAS) across all datasets of a joint fit.

    Each panel uses that dataset's own native probe axis and unit, making it
    straightforward to inspect multi-region or multi-technique fits side-by-side
    (``layout="horizontal"``, default) or stacked vertically (``layout="vertical"``).

    Parameters
    ----------
    fit : JointGlobalFit or LoadedJointFit
        Converged or previewed joint multi-dataset fit result.
    datasets : Dataset1D or sequence of Dataset1D, optional
        Source dataset(s) supplying units or steady-state reference spectra.
    layout : {'horizontal', 'vertical', 'grid'}, default 'horizontal'
        Subplot arrangement: ``'horizontal'`` (``1 × M`` side-by-side),
        ``'vertical'`` (``M × 1`` stacked), or ``'grid'`` (2-column grid for ``M >= 3``).
    sharey : bool, default False
        Share the vertical ΔA axis across panels. Leave ``False`` when panels
        have different signal magnitudes or units.
    single_legend : bool, default True
        When ``True`` and multiple panels are drawn, show the species legend only
        on the first panel to avoid repetition.
    recover_gsb : bool, default False
        Overlay/plot pure-positive GSB/SE-recovered spectra when available.
    gs_spectra, em_spectra : array_like or sequence, optional
        Optional per-dataset ground-state absorption / emission spectra for recovery.
    ax : matplotlib.axes.Axes or sequence of Axes, optional
        Pre-created target axes (must contain at least ``len(fit.datasets)`` axes).
    fig : matplotlib.figure.Figure, optional
        Pre-created Matplotlib figure (cleared and subdivided when ``ax is None``).
    figsize : tuple of (float, float), optional
        Figure dimensions when creating a new figure.
    titles : bool or sequence of str, default True
        ``True`` draws automatic dataset titles with probe unit and spectra kind;
        ``False`` omits titles; a sequence overrides each panel title.
    **plot_kwargs
        Forwarded to ``pymorgan.Dataset1D.plot_species_spectra``.

    Returns
    -------
    tuple of matplotlib.axes.Axes
        Axes for the ``M`` dataset panels.
    """
    import matplotlib.pyplot as plt
    import pymorgan as pm

    pm.apply_style()

    sub_fits = list(getattr(fit, "datasets", []) or [])
    if not sub_fits:
        raise ValueError("fit must be a joint fit result with at least one dataset entry")
    m_ds = len(sub_fits)

    nrows, ncols, default_size = _normalise_layout(layout, m_ds)
    ds_seq = _resolve_sequence_arg(datasets, m_ds)
    gs_seq = _resolve_sequence_arg(gs_spectra, m_ds)
    em_seq = _resolve_sequence_arg(em_spectra, m_ds)
    labels = list(getattr(fit, "labels", []) or [f"dataset_{i + 1}" for i in range(m_ds)])

    if ax is not None:
        if isinstance(ax, (list, tuple, np.ndarray)):
            axes_list = list(np.atleast_1d(ax).ravel())
        else:
            axes_list = [ax]
        if len(axes_list) < m_ds:
            raise ValueError(f"expected at least {m_ds} Axes, got {len(axes_list)}")
        if fig is None:
            fig = axes_list[0].figure
    elif fig is not None:
        try:
            fig.set_layout_engine(None)
        except Exception:
            pass
        fig.clear()
        raw_axes = fig.subplots(nrows, ncols, sharey=bool(sharey))
        axes_list = list(np.atleast_1d(raw_axes).ravel())
    else:
        fig, raw_axes = plt.subplots(
            nrows, ncols, figsize=figsize or default_size, sharey=bool(sharey)
        )
        axes_list = list(np.atleast_1d(raw_axes).ravel())

    for d_idx in range(m_ds):
        ax_d = axes_list[d_idx]
        sub = sub_fits[d_idx]
        ds_item = ds_seq[d_idx]
        sds = _build_sub_dataset(sub, ds_item)
        S_raw, taus, tau_err, is_fix, mtype = sub.as_species_args()
        S_plot = np.asarray(S_raw, dtype=float)

        want_gsb = bool(recover_gsb) and (
            not str(mtype).strip().lower().startswith("parallel") or bool(allow_das)
        )
        if want_gsb:
            try:
                from ..io.export import _resolve_gsb_recovery

                s_abs_kin, _ = _resolve_gsb_recovery(
                    sub,
                    np.asarray(sds.probe, dtype=float).ravel(),
                    dataset=ds_item,
                    recover_gsb=True,
                    gs_spectrum=gs_seq[d_idx],
                    em_spectrum=em_seq[d_idx],
                    gs_scale=gs_scale,
                    em_scale=em_scale,
                    gs_method=gs_method,
                    apply_se_correction=apply_se_correction,
                    clip_negative=clip_negative,
                    allow_das=allow_das,
                )
                if s_abs_kin is not None:
                    S_plot = s_abs_kin
            except Exception:
                pass

        sds.plot_species_spectra(
            S_plot,
            taus,
            tau_err,
            is_fix,
            mtype,
            ax=ax_d,
            species_labels=sub.species_labels(),
            **plot_kwargs,
        )

        if titles is True:
            lbl = labels[d_idx] if d_idx < len(labels) else f"dataset_{d_idx + 1}"
            st = getattr(sub, "settings", None)
            if not isinstance(st, dict):
                st = getattr(sub, "meta", {}).get("settings", {}) if isinstance(getattr(sub, "meta", None), dict) else {}
            pu_raw = (st.get("probe_unit") if isinstance(st, dict) else None) or (
                (getattr(ds_item, "units", {}) or {}).get("unitsL_ltx") if ds_item is not None else ""
            )
            pu_mpl = _format_unit_mpl(pu_raw)
            unit_tag = f" ({pu_mpl})" if pu_mpl else ""
            ax_d.set_title(
                f"[{d_idx + 1}] {lbl}{unit_tag} — {sub.spectra_kind}",
                fontsize=11,
                fontweight="bold",
            )
        elif isinstance(titles, Sequence) and not isinstance(titles, str) and d_idx < len(titles):
            ax_d.set_title(str(titles[d_idx]), fontsize=11, fontweight="bold")

        if sharey and ncols > 1 and (d_idx % ncols) > 0:
            ax_d.set_ylabel("")

        if single_legend and m_ds > 1 and d_idx > 0:
            leg = ax_d.get_legend()
            if leg is not None:
                leg.remove()

    for extra_ax in axes_list[m_ds:]:
        extra_ax.set_visible(False)

    if fig is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fig.tight_layout(pad=0.7, w_pad=0.6, h_pad=0.6)
            except Exception:
                pass

    return tuple(axes_list[:m_ds])
