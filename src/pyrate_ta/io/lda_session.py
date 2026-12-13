"""Saving, reopening and exporting a lifetime density analysis (LDA).

Session file
------------
``.prlda`` -- like the fit session (``.prfit``), a compressed ``.npz`` holding the
arrays (lifetime map, residuals, axes, the regularisation scan) together with a JSON
reproducibility payload (regulariser, strength and how it was chosen, grid, prior,
noise level, windows, units, peaks).  Unlike a reopened fit, a reopened LDA is a
plain :class:`~pyrate_ta.results.lda_result.LDAResult`: it is a pure data object with
nothing to refit, so every plot and export works on it directly.

Exports
-------
:func:`export_lda_results` writes, under a shared timestamp,

* ``<stem>_LDA_map_<ts>.pdat``     -- the map ``S(tau, probe)`` (PyMORGAN PDAT);
* ``<stem>_LDA_profile_<ts>.csv``  -- ``tau``, ``A(tau)``, ``D(tau)`` and, when present,
  the bootstrap standard deviation of ``A``;
* ``<stem>_LDA_scan_<ts>.csv``     -- the regularisation scan (strength, L-curve
  coordinates, GCV and, for MaxEnt, the log posterior), when a scan was made;
* ``<stem>_LDA_summary_<ts>.txt``  -- a readable report including the citations;
* ``<stem>_LDA_<ts>.prlda``         -- the session (``include_session=True``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..log import get_logger
from ..results.lda_result import LDAResult
from .export import _write_delimited_table, make_timestamp
from .session import _jsonable

logger = get_logger(__name__)

#: Bumped when the layout of the ``.prlda`` payload changes incompatibly.
LDA_FORMAT_VERSION = 1

_SUFFIX = ".prlda"
_ARRAY_FIELDS = (
    "tau_grid",
    "S_map",
    "residuals",
    "D_fit",
    "offset_spectrum",
    "t",
    "probe",
    "alphas",
    "gcv_scores",
    "l_curve_points",
    "bootstrap_std",
    "posterior_std",
    "log_evidence",
)
_SCALAR_FIELDS = (
    "alpha_opt",
    "penalty",
    "alpha_method",
    "irf_fwhm",
    "t0",
    "svd_components",
    "non_negative",
    "coherent_artifact",
    "constant_offset",
    "penalise_offset",
    "n_bootstraps",
    "regulariser",
    "nef",
    "maxent_prior",
    "sigma",
    "chi2_red",
    "entropy",
    "n_good",
    "convergence",
    "alpha_averaged",
    "source",
)


class ExportedLDAPaths(NamedTuple):
    """Files written by :func:`export_lda_results` (``None`` when not written)."""

    map_pdat: Path
    profile: Path
    scan: Path | None
    summary: Path
    session: Path | None


# --------------------------------------------------------------------------- #
#                                 Session                                     #
# --------------------------------------------------------------------------- #
def _lda_metadata(res: LDAResult) -> dict:
    from ..__about__ import __version__

    meta = {
        "format_version": LDA_FORMAT_VERSION,
        "pyrate_version": __version__,
        "result_class": type(res).__name__,
        "delay_range": res.delay_range,
        "probe_range": res.probe_range,
        "units": dict(res.units or {}),
        "settings": dict(res.settings or {}),
        "peaks": list(res.peaks or []),
    }
    for name in _SCALAR_FIELDS:
        meta[name] = getattr(res, name, None)
    return _jsonable(meta)


def save_lda(path: str | os.PathLike[str], res: LDAResult) -> Path:
    """Write an LDA result to a ``.prlda`` session file (suffix added when missing)."""
    target = Path(path)
    if target.suffix != _SUFFIX:
        target = target.with_suffix(_SUFFIX)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name in _ARRAY_FIELDS:
        value = getattr(res, name, None)
        if value is not None:
            arrays[name] = np.asarray(value)
    with target.open("wb") as handle:
        np.savez_compressed(handle, meta=json.dumps(_lda_metadata(res), indent=1), **arrays)
    logger.info("LDA session written to %s", target)
    return target


def _range(value) -> tuple[float, float] | None:
    if value is None:
        return None
    lo, hi = value
    return (float(lo), float(hi))


def load_lda(path: str | os.PathLike[str]) -> LDAResult:
    """Reopen a ``.prlda`` session as an :class:`LDAResult`."""
    source = Path(path)
    with np.load(source, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {name: np.array(data[name]) for name in data.files if name != "meta"}
    version = int(meta.get("format_version", 0))
    if version > LDA_FORMAT_VERSION:
        raise ValueError(
            f"{source.name} was written by a newer PyRATE-TA (LDA format {version}); "
            f"this version reads format {LDA_FORMAT_VERSION}"
        )
    if "tau_grid" not in arrays or "S_map" not in arrays:
        raise ValueError(f"{source.name} is not an LDA session (no lifetime map)")

    kwargs = {name: arrays.get(name) for name in _ARRAY_FIELDS}
    for name in _SCALAR_FIELDS:
        if name in meta:
            kwargs[name] = meta[name]
    kwargs["alpha_opt"] = float(meta["alpha_opt"])
    kwargs["delay_range"] = _range(meta.get("delay_range"))
    kwargs["probe_range"] = _range(meta.get("probe_range"))
    kwargs["units"] = dict(meta.get("units") or {})
    kwargs["settings"] = dict(meta.get("settings") or {})
    kwargs["peaks"] = list(meta.get("peaks") or [])
    for name in ("svd_components", "n_bootstraps"):
        kwargs[name] = int(kwargs.get(name) or 0)
    for name in ("non_negative", "coherent_artifact", "constant_offset", "penalise_offset", "alpha_averaged"):
        kwargs[name] = bool(kwargs.get(name, False))
    kwargs["t0"] = float(kwargs.get("t0") or 0.0)
    return LDAResult(**kwargs)


def default_lda_session_path(source: str | os.PathLike[str] | None, directory=None) -> Path:
    """``<dataset stem>_LDA.prlda`` next to the dataset (or in ``directory``)."""
    if source:
        src = Path(source)
        folder = Path(directory) if directory is not None else src.parent
        return folder / f"{src.stem}_LDA{_SUFFIX}"
    folder = Path(directory) if directory is not None else Path.cwd()
    return folder / f"dataset_LDA{_SUFFIX}"


# --------------------------------------------------------------------------- #
#                                 Exports                                     #
# --------------------------------------------------------------------------- #
def _time_unit(res: LDAResult) -> str:
    units = res.units or {}
    return str(units.get("unitsT_ltx") or units.get("time_unit") or "")


def _strength_name(res: LDAResult) -> str:
    return "lambda" if res.regulariser == "maxent" else "alpha"


def format_lda_report(res: LDAResult, timestamp: str | None = None) -> str:
    """Human-readable report of an LDA result: settings, quality figures, peaks, citations."""
    from ..__about__ import __version__

    tu = _time_unit(res)
    unit = f" {tu}" if tu else ""
    maxent = res.regulariser == "maxent"
    lines = [
        f"PyRATE-TA v{__version__} - Lifetime Density Analysis",
        f"Exported: {timestamp or make_timestamp()}",
    ]
    if res.source:
        lines.append(f"Source: {res.source}")
    lines += ["", res.summary(), "", "Settings"]
    lines.append(
        f"  Lifetime grid       : {res.n_taus} points ({res.points_per_decade:.3g} per decade), "
        f"{res.tau_grid.min():.4g} - {res.tau_grid.max():.4g}{unit}"
    )
    if maxent:
        lines.append(
            "  Regulariser         : signed maximum entropy (Hobson-Lasenby S1), one lambda for all probes"
        )
        lines.append(f"  NEF                 : {res.nef}")
        if getattr(res, "maxent_prior", None) == "per_point":
            lines.append("  Prior               : per grid point (M0*10^-NEF/Nk)")
        elif getattr(res, "maxent_prior", None) == "per_probe":
            lines.append("  Prior               : per probe (M0*10^-NEF)")
        if res.sigma is not None:
            lines.append(f"  Noise sigma         : {res.sigma:.4g}")
    else:
        lines.append(f"  Regulariser         : Tikhonov, penalty {res.penalty}")
        lines.append(f"  Non-negative        : {res.non_negative}")
    name = _strength_name(res)
    lines.append(
        f"  {name:<20}: {res.alpha_opt:.6g} (log10 = {np.log10(res.alpha_opt):.4g}), via {res.alpha_method}"
    )
    lines.append(
        f"  t0 / IRF FWHM       : {res.t0:.4g} / {res.irf_fwhm if res.irf_fwhm is not None else 'none'}"
    )
    if getattr(res, "constant_offset", False):
        mode = "regularised (in S1 / ridge)" if getattr(res, "penalise_offset", False) else "unpenalised (projected)"
        lines.append(f"  Constant offset a0  : yes ({mode})")
    if getattr(res, "coherent_artifact", False):
        lines.append("  Coherent artefact   : yes")
    if res.svd_components:
        lines.append(f"  SVD pre-filter      : {res.svd_components} components")
    if res.delay_range is not None:
        lines.append(
            f"  Delay window        : {res.delay_range[0]:.4g} - {res.delay_range[1]:.4g}{unit}"
        )
    if res.probe_range is not None:
        lines.append(f"  Probe window        : {res.probe_range[0]:.4g} - {res.probe_range[1]:.4g}")
    if maxent:
        lines += ["", "Quality"]
        if res.chi2_red is not None:
            lines.append(f"  chi2 / N            : {res.chi2_red:.4g}")
        if res.entropy is not None:
            lines.append(f"  Entropy S           : {res.entropy:.4g}")
        if res.n_good is not None:
            lines.append(f"  Good observations   : {res.n_good:.4g}")
        if res.convergence is not None:
            lines.append(f"  Convergence t (max) : {res.convergence:.2g}")
        if res.posterior_std is not None:
            lines.append("  Error bars          : posterior (Gaussian approximation)")
        if res.alpha_averaged:
            lines.append("  Averaged over lambda: yes")
    if res.peaks:
        lines += ["", f"Peaks of A(tau){' (' + tu + ')' if tu else ''}"]
        for p in res.peaks:
            lines.append(f"  tau = {p['tau']:.4g}   A = {p['amplitude']:.4g}")
    lines += ["", res.format_citations()]
    return "\n".join(lines) + "\n"


def export_lda_results(
    res: LDAResult,
    directory: str | os.PathLike[str] | None = None,
    *,
    stem: str | None = None,
    timestamp: str | None = None,
    include_session: bool = True,
    fmt: str = "%.12g",
) -> ExportedLDAPaths:
    """Export the map, the lifetime profile, the scan, a summary and the session.

    ``stem`` defaults to the dataset name (``res.source``) or ``"dataset"``; ``directory``
    to the dataset folder or the current directory.  All files share ``timestamp``.
    """
    ts = timestamp or make_timestamp()
    src = Path(res.source) if res.source else None
    if stem is None:
        stem = src.stem if src is not None else "dataset"
    if directory is None:
        directory = src.parent if src is not None and src.parent.exists() else Path.cwd()
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    map_path = res.to_pdat(out / f"{stem}_LDA_map_{ts}.pdat")

    tu = _time_unit(res)
    tau_hdr = f"tau ({tu})" if tu else "tau"
    cols = [
        res.tau_grid,
        res.integrated_dynamics("abs"),
        res.integrated_dynamics("dynamical_content"),
    ]
    hdr = [tau_hdr, "A(tau) = sum |S|", "D_RMS(tau) = sqrt(mean S^2)"]
    if res.bootstrap_std is not None:
        cols.append(np.asarray(res.bootstrap_std, dtype=float))
        hdr.append("std A(tau) (bootstrap)")
    if res.posterior_std is not None:
        cols.append(np.asarray(res.posterior_std, dtype=float))
        hdr.append("std A(tau) (posterior)")
    profile_path = _write_delimited_table(
        out / f"{stem}_LDA_profile_{ts}.csv", hdr, np.column_stack(cols), delimiter=",", fmt=fmt
    )

    scan_path = None
    if res.alphas is not None:
        name = _strength_name(res)
        cols = [np.asarray(res.alphas, dtype=float)]
        hdr = [name]
        if res.l_curve_points is not None:
            pts = np.asarray(res.l_curve_points, dtype=float)
            cols += [pts[:, 0], pts[:, 1]]
            hdr += (
                ["log10 chi2", "log10 (-S)"]
                if res.regulariser == "maxent"
                else ["log10 ||D - C S^T||", "log10 ||L S^T||"]
            )
        if res.gcv_scores is not None:
            cols.append(np.asarray(res.gcv_scores, dtype=float))
            hdr.append("GCV")
        if res.log_evidence is not None:
            cols.append(np.asarray(res.log_evidence, dtype=float))
            hdr.append("log posterior")
        scan_path = _write_delimited_table(
            out / f"{stem}_LDA_scan_{ts}.csv", hdr, np.column_stack(cols), delimiter=",", fmt=fmt
        )

    if getattr(res, "offset_spectrum", None) is not None:
        probe_ax = np.asarray(
            res.probe if res.probe is not None else np.arange(len(res.offset_spectrum)),
            dtype=float,
        )
        _write_delimited_table(
            out / f"{stem}_LDA_offset_{ts}.csv",
            ["probe", "offset_a0"],
            np.column_stack([probe_ax, np.asarray(res.offset_spectrum, dtype=float)]),
            delimiter=",",
            fmt=fmt,
        )

    summary_path = out / f"{stem}_LDA_summary_{ts}.txt"
    summary_path.write_text(format_lda_report(res, ts), encoding="utf-8")

    session_path = save_lda(out / f"{stem}_LDA_{ts}{_SUFFIX}", res) if include_session else None
    logger.info("LDA results exported to %s", out)
    return ExportedLDAPaths(map_path, profile_path, scan_path, summary_path, session_path)
