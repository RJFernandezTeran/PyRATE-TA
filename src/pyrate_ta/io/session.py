"""Saving and reopening a fit session.

One file, ``.prfit``, holding both halves of a result: the arrays (spectra,
concentration profiles, residuals, axes) as a compressed ``.npz``, and the
reproducibility payload as a JSON string inside it. Keeping them together means
a saved fit cannot lose its provenance -- a spectra file with no record of the
model, the window fitted or the noise weighting is not reproducible, and the
whole point of the payload is that it travels with the numbers.

What is written
---------------
* model identity: family, component count, and the scheme *in its own
  notation* when there is one, so a target fit reopens as editable text;
* the parameters, their uncertainties, the fixed/free mask and the bounds;
* what the fit actually saw: delay and probe ranges, clipping, detector,
  source file, and where the noise came from;
* the solver's report and the statistic, including which kind it is.

The format is PyRATE's own and deliberately simple: ``numpy`` and a JSON
document, no third-party dependency and nothing that needs this package's
version to read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..log import get_logger

logger = get_logger(__name__)

#: Bumped when the layout of the JSON payload changes incompatibly.
FORMAT_VERSION = 2
SINGLE_FORMAT_VERSION = 1

_SUFFIX = ".prfit"
_ARRAY_FIELDS = (
    "taus",
    "tau_err",
    "is_fixed",
    "S",
    "S_abs",
    "C",
    "R",
    "t",
    "probe",
    "covariance",
    "K",
)


def _jsonable(value):
    """Convert a payload value into something ``json`` can write."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _metadata(fit) -> dict:
    """The reproducibility payload, as a plain dictionary."""
    from ..__about__ import __version__

    report = getattr(fit, "report", None)
    statistic = getattr(fit, "statistic", None)
    weights = getattr(fit, "weights", None)

    meta = {
        "format_version": SINGLE_FORMAT_VERSION,
        "pyrate_version": __version__,
        "result_class": type(fit).__name__,
        "model_type": str(fit.model_type),
        "n_components": int(fit.n_components),
        # Without this, a reopened fit cannot tell which columns of S are
        # spectra and which are the coherent artefact.
        "n_artifact": int(getattr(fit, "n_artifact", 0) or 0),
        "param_names": list(fit.param_names),
        "t0": float(fit.t0),
        "t0_err": fit.t0_err,
        "irf_fwhm": fit.irf_fwhm,
        "irf_err": fit.irf_err,
        "delay_range": fit.delay_range,
        "probe_range": fit.probe_range,
        "t_min": fit.t_min,
        "detector": int(fit.detector),
        "source": fit.source,
        "timestamp": getattr(fit, "timestamp", None),
        "sorted_by_lifetime": bool(fit.sorted_by_lifetime),
        "settings": dict(fit.settings or {}),
        "initial_params": fit.initial_params,
        "bounds": fit.bounds,
        "gs_scale": getattr(fit, "gs_scale", None),
        "em_scale": getattr(fit, "em_scale", None),
        "gs_source": getattr(fit, "gs_source", None),
        "a_min": getattr(fit, "a_min", None),
        "a_max": getattr(fit, "a_max", None),
        "gs_stoichiometry": getattr(fit, "gs_stoichiometry", None),
        "bleach_method": getattr(fit, "bleach_method", None),
        "fixed_spectra_info": getattr(fit, "fixed_spectra_info", None),
        "zero_windows": getattr(fit, "zero_windows", None),
        "sign_mask": getattr(fit, "sign_mask", None),
        # A target fit reopens as editable text, not as an opaque matrix.
        "scheme_key": getattr(fit, "scheme_key", None),
        "scheme_label": getattr(fit, "scheme_label", None),
        "scheme_text": getattr(fit, "scheme_text", None),
        "eigenvalues": getattr(fit, "eigenvalues", None),
    }
    if statistic is not None:
        meta["statistic"] = {
            "kind": statistic.kind,
            "value": float(statistic.value),
            "value_nonlinear_dof": statistic.value_nonlinear_dof,
            "n_points": int(statistic.n_points),
            "n_nonlinear": int(statistic.n_nonlinear),
            "n_amplitudes": int(statistic.n_amplitudes),
            "dof": int(statistic.dof),
            "weighted": bool(statistic.weighted),
            "noise_source": statistic.noise_source,
        }
    if report is not None:
        meta["report"] = {
            "converged": bool(report.converged),
            "status": int(report.status),
            "message": str(report.message),
            "n_evaluations": int(report.n_evaluations),
            "cost": float(report.cost),
            "optimality": float(report.optimality),
            "method": str(report.method),
            "max_iterations": int(report.max_iterations),
            "at_bounds": list(report.at_bounds),
        }
    if weights is not None:
        meta["weights"] = {
            "weighted": bool(weights.weighted),
            "n_points": int(weights.n_points),
            "n_masked": int(weights.n_masked),
            "floor": weights.floor,
            "n_floored": int(weights.n_floored),
            "source": weights.source,
        }
    return _jsonable(meta)


def _joint_metadata(fit) -> dict:
    """Reproducibility payload for a joint multi-dataset fit session (format v2)."""
    from ..__about__ import __version__

    report = getattr(fit, "report", None)
    statistic = getattr(fit, "statistic", None)
    meta = {
        "format_version": FORMAT_VERSION,
        "is_joint": True,
        "pyrate_version": __version__,
        "result_class": type(fit).__name__,
        "model_type": str(fit.model_type),
        "spectra_mode": str(fit.spectra_mode),
        "n_components": int(fit.n_components),
        "labels": list(getattr(fit, "labels", [])),
        "c0_list": [np.asarray(c, dtype=float).tolist() for c in getattr(fit, "c0_list", [])],
        "t0_mode": str(getattr(fit, "t0_mode", "fixed")),
        "irf_mode": str(getattr(fit, "irf_mode", "fixed")),
        "irf_fwhms": list(getattr(fit, "irf_fwhms", [])),
        "balance_mode": str(getattr(fit, "balance_mode", "none")),
        "equalize_dataset_weights": bool(getattr(fit, "equalize_dataset_weights", True)),
        "param_names": list(getattr(fit, "param_names", [])),
        "initial_params": getattr(fit, "initial_params", None),
        "bounds": getattr(fit, "bounds", None),
        "sorted_by_lifetime": bool(getattr(fit, "sorted_by_lifetime", False)),
        "settings": dict(getattr(fit, "settings", {}) or {}),
        "timestamp": getattr(fit, "timestamp", None),
        "gs_scale": getattr(fit, "gs_scale", None),
        "em_scale": getattr(fit, "em_scale", None),
        "gs_source": getattr(fit, "gs_source", None),
        "a_min": getattr(fit, "a_min", None),
        "a_max": getattr(fit, "a_max", None),
        "gs_stoichiometry": getattr(fit, "gs_stoichiometry", None),
        "bleach_method": getattr(fit, "bleach_method", None),
        "fixed_spectra_info": getattr(fit, "fixed_spectra_info", None),
        "zero_windows": getattr(fit, "zero_windows", None),
        "sign_mask": getattr(fit, "sign_mask", None),
        "scheme_key": getattr(fit, "scheme_key", None),
        "scheme_label": getattr(fit, "scheme_label", None),
        "scheme_text": getattr(fit, "scheme_text", None),
        "eigenvalues": getattr(fit, "eigenvalues", None),
        "identifiable": getattr(fit, "identifiable", None),
        "unidentified_params": list(getattr(fit, "unidentified_params", []) or []),
        "datasets": [_metadata(sub) for sub in fit.datasets],
    }
    if statistic is not None:
        meta["statistic"] = {
            "kind": statistic.kind,
            "value": float(statistic.value),
            "value_nonlinear_dof": statistic.value_nonlinear_dof,
            "n_points": int(statistic.n_points),
            "n_nonlinear": int(statistic.n_nonlinear),
            "n_amplitudes": int(statistic.n_amplitudes),
            "dof": int(statistic.dof),
            "weighted": bool(statistic.weighted),
            "noise_source": statistic.noise_source,
            "extra": dict(getattr(statistic, "extra", {}) or {}),
        }
    if report is not None:
        meta["report"] = {
            "converged": bool(report.converged),
            "status": int(report.status),
            "message": str(report.message),
            "n_evaluations": int(report.n_evaluations),
            "cost": float(report.cost),
            "optimality": float(report.optimality),
            "method": str(report.method),
            "max_iterations": int(report.max_iterations),
            "at_bounds": list(report.at_bounds),
        }
    return _jsonable(meta)


_JOINT_ARRAY_FIELDS = (
    "taus",
    "tau_err",
    "is_fixed",
    "covariance",
    "K",
    "S",
    "S_abs",
    "probe",
    "etas",
    "eta_err",
    "eta_is_fixed",
    "t0s",
    "t0_errs",
    "irf_errs",
    "dataset_weights",
    "alpha_equalize",
    "estimated_sigmas",
)


def save_fit(path, fit) -> Path:
    """Write a single-dataset or joint fit result to a ``.prfit`` file.

    Parameters
    ----------
    path : str or Path
        Destination. The ``.prfit`` suffix is added when missing.
    fit : KineticFit or JointGlobalFit
        Any single-dataset or joint result from :mod:`pyrate_ta.fit`.

    Returns
    -------
    pathlib.Path
        The file actually written.
    """
    target = Path(path)
    if target.suffix != _SUFFIX:
        target = target.with_suffix(_SUFFIX)
    target.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(fit, "datasets"):
        arrays: dict[str, np.ndarray] = {}
        for name in _JOINT_ARRAY_FIELDS:
            value = getattr(fit, name, None)
            if value is not None:
                arrays[name] = np.asarray(value)
        sh_refs = getattr(fit, "reference_spectra", None)
        if isinstance(sh_refs, dict):
            for rk, (rx, ry) in sh_refs.items():
                arrays[f"ref_x_{int(rk)}"] = np.asarray(rx, dtype=float)
                arrays[f"ref_y_{int(rk)}"] = np.asarray(ry, dtype=float)
        for i, sub in enumerate(fit.datasets):
            for name in _ARRAY_FIELDS:
                val = getattr(sub, name, None)
                if val is not None:
                    arrays[f"ds{i}_{name}"] = np.asarray(val)
            sub_refs = getattr(sub, "reference_spectra", None)
            if isinstance(sub_refs, dict):
                for rk, (rx, ry) in sub_refs.items():
                    arrays[f"ds{i}_ref_x_{int(rk)}"] = np.asarray(rx, dtype=float)
                    arrays[f"ds{i}_ref_y_{int(rk)}"] = np.asarray(ry, dtype=float)
            w_sub = getattr(sub, "weights", None)
            w_arr = (
                getattr(w_sub, "w", None)
                if w_sub is not None and getattr(w_sub, "weighted", False)
                else getattr(sub, "weights_w", None)
            )
            if w_arr is not None:
                arrays[f"ds{i}_weights_w"] = np.asarray(w_arr)
        with target.open("wb") as handle:
            np.savez_compressed(handle, meta=json.dumps(_joint_metadata(fit), indent=1), **arrays)
        logger.info("Joint fit session written to %s", target)
        return target

    arrays = {}
    for name in _ARRAY_FIELDS:
        value = getattr(fit, name, None)
        if value is not None:
            arrays[name] = np.asarray(value)
    weights = getattr(fit, "weights", None)
    w_arr = (
        getattr(weights, "w", None)
        if weights is not None and getattr(weights, "weighted", False)
        else getattr(fit, "weights_w", None)
    )
    if w_arr is not None:
        arrays["weights_w"] = np.asarray(w_arr)
    refs = getattr(fit, "reference_spectra", None)
    if isinstance(refs, dict):
        for rk, (rx, ry) in refs.items():
            arrays[f"ref_x_{int(rk)}"] = np.asarray(rx, dtype=float)
            arrays[f"ref_y_{int(rk)}"] = np.asarray(ry, dtype=float)

    with target.open("wb") as handle:
        np.savez_compressed(handle, meta=json.dumps(_metadata(fit), indent=1), **arrays)
    logger.info("Fit session written to %s", target)
    return target


def _statistic_from_meta(raw):
    """Reconstruct a :class:`~pyrate_ta.fit.cost.FitStatistic` from ``meta['statistic']``."""
    if raw is None or not isinstance(raw, dict):
        return raw
    from ..fit.cost import FitStatistic

    return FitStatistic(
        kind=str(raw.get("kind", "ssr")),
        value=float(raw.get("value", np.nan)),
        n_points=int(raw.get("n_points", 0)),
        n_nonlinear=int(raw.get("n_nonlinear", 0)),
        n_amplitudes=int(raw.get("n_amplitudes", 0)),
        dof=int(raw.get("dof", 0)),
        weighted=bool(raw.get("weighted", False)),
        value_nonlinear_dof=(
            None
            if raw.get("value_nonlinear_dof") is None
            else float(raw["value_nonlinear_dof"])
        ),
        noise_source=raw.get("noise_source"),
        extra=dict(raw.get("extra") or {}),
    )


class LoadedFit:
    """A reopened fit: the arrays as attributes, the payload as ``meta``.

    Deliberately *not* a live :class:`~pyrate_ta.results.KineticFit`. A reopened
    session has no dataset behind it and cannot be refitted as it stands, and
    returning something that looks like a fresh result would invite exactly
    that. Everything needed to set the fit up again is in :attr:`meta`.
    """

    def __init__(self, meta: dict, arrays: dict):
        self.meta = meta
        self._arrays = arrays
        for name, value in arrays.items():
            setattr(self, name, value)
        # Normalize int-keyed constraint metadata & reference curve dicts
        if isinstance(meta.get("fixed_spectra_info"), dict):
            meta["fixed_spectra_info"] = {int(k): v for k, v in meta["fixed_spectra_info"].items()}
        if isinstance(meta.get("zero_windows"), dict):
            meta["zero_windows"] = {int(k): v for k, v in meta["zero_windows"].items()}
        refs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for k in arrays:
            if k.startswith("ref_x_"):
                idx_s = k[len("ref_x_") :]
                y_key = f"ref_y_{idx_s}"
                if y_key in arrays:
                    refs[int(idx_s)] = (np.asarray(arrays[k], dtype=float), np.asarray(arrays[y_key], dtype=float))
        self.reference_spectra = refs or None

    def __getattr__(self, name):  # only reached for names not set above
        if name in self.meta:
            return self.meta[name]
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        kind = self.meta.get("model_type", "?")
        n = self.meta.get("n_components", "?")
        return f"LoadedFit({kind}, {n} component(s), from {self.meta.get('source')!r})"

    @property
    def converged(self) -> bool:
        return bool(self.meta.get("report", {}).get("converged", False))

    @property
    def statistic(self):
        return _statistic_from_meta(self.meta.get("statistic"))

    @property
    def n_infinite(self) -> int:
        """Number of non-decaying (offset) components."""
        return int(np.count_nonzero(~np.isfinite(getattr(self, "taus", []))))

    @property
    def spectra_kind(self) -> str:
        """What this reopened fit's amplitude spectra are called: DAS, EAS or SAS."""
        return {"Parallel": "DAS", "Sequential": "EAS", "Target": "SAS"}.get(
            str(self.meta.get("model_type", "")), "spectra"
        )

    @property
    def n_kinetic(self) -> int:
        """Columns of ``C``/``S`` that are kinetic components, artefact aside."""
        S = getattr(self, "S", None)
        taus = getattr(self, "taus", [])
        total = int(np.shape(S)[1]) if S is not None else len(taus)
        return max(total - int(self.meta.get("n_artifact", 0) or 0), 0)

    @property
    def artifact_spectra(self):
        """Amplitude spectra of the coherent-artefact columns, or ``None``."""
        if not self.meta.get("n_artifact") or getattr(self, "S", None) is None:
            return None
        return np.asarray(self.S)[:, self.n_kinetic :]

    def as_species_args(self):
        """Return ``(Sfit, Taus, TauErr, isFixTau, modelType)`` for PyMORGAN plots."""
        taus = np.asarray(getattr(self, "taus", []))
        tau_err = np.asarray(getattr(self, "tau_err", np.full(len(taus), np.nan)))
        is_fixed = np.asarray(getattr(self, "is_fixed", np.zeros(len(taus), dtype=bool)), dtype=bool)
        return (
            np.asarray(self.S)[:, : self.n_kinetic],
            taus,
            tau_err,
            is_fixed,
            str(self.meta.get("model_type", "")),
        )

    def species_labels(self) -> list[str]:
        """Names of the species/compartments for DAS/EAS/SAS plots and exports."""
        from ..plot.concentrations import species_labels_for

        return species_labels_for(self)

    def summary(self) -> str:
        """The same shape of summary a live result prints."""
        from ..helpers import format_lifetime

        lines = [
            f"{self.meta.get('model_type')} fit, {self.meta.get('n_components')} component(s)"
            + (f" from {self.meta['source']}" if self.meta.get("source") else ""),
        ]
        report = self.meta.get("report")
        if report:
            head = "converged" if report["converged"] else "DID NOT CONVERGE"
            lines.append(f"{head} ({report['method']}): {report['message']}")
        taus = np.atleast_1d(getattr(self, "taus", []))
        errs = np.atleast_1d(getattr(self, "tau_err", np.full(len(taus), np.nan)))
        fixed = np.atleast_1d(getattr(self, "is_fixed", np.zeros(len(taus), bool)))
        for i, tau in enumerate(taus):
            flag = " (fixed)" if bool(fixed[i]) else ""
            err = errs[i] if i < errs.size else np.nan
            if np.isfinite(err):
                lines.append(f"  tau{i + 1} = {format_lifetime(tau)} +/- {err:.3g}{flag}")
            else:
                lines.append(f"  tau{i + 1} = {format_lifetime(tau)}{flag}")
        statistic = self.meta.get("statistic")
        if statistic:
            lines.append(f"  {statistic['kind']} = {statistic['value']:.5g}")
        from ..results.fits import _format_constraints_summary_lines

        lines.extend(_format_constraints_summary_lines(self))
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    #                             Exporting                              #
    # ------------------------------------------------------------------ #
    def format_report(
        self,
        *,
        dataset=None,
        timestamp: str | None = None,
        bleach_result=None,
    ) -> str:
        """Format a detailed terminal-style fit report string."""
        from .export import format_fit_report

        return format_fit_report(
            self, dataset=dataset, timestamp=timestamp, bleach_result=bleach_result
        )

    def export_spectra(
        self,
        path=None,
        *,
        dataset=None,
        recover_gsb: bool = False,
        S_abs=None,
        bleach_result=None,
        gs_spectrum=None,
        em_spectrum=None,
        gs_scale="auto",
        em_scale="auto",
        gs_method="positivity",
        gs_stoichiometry=None,
        emissive_mask=None,
        apply_se_correction: bool = True,
        clip_negative: bool = False,
        allow_das: bool = False,
        include_artifact: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        write_summary: bool = False,
        directory=None,
        fmt: str = "%.12g",
    ) -> Path:
        """Export DAS/EAS/SAS spectra to a single-header CSV file."""
        from .export import export_spectra

        return export_spectra(
            self,
            path,
            dataset=dataset,
            recover_gsb=recover_gsb,
            S_abs=S_abs,
            bleach_result=bleach_result,
            gs_spectrum=gs_spectrum,
            em_spectrum=em_spectrum,
            gs_scale=gs_scale,
            em_scale=em_scale,
            gs_method=gs_method,
            gs_stoichiometry=gs_stoichiometry,
            emissive_mask=emissive_mask,
            apply_se_correction=apply_se_correction,
            clip_negative=clip_negative,
            allow_das=allow_das,
            include_artifact=include_artifact,
            metadata=metadata,
            timestamp=timestamp,
            write_summary=write_summary,
            directory=directory,
            fmt=fmt,
        )

    def export_concentrations(
        self,
        path=None,
        *,
        dataset=None,
        normalise: bool = False,
        include_irf: bool = True,
        include_artifact: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        write_summary: bool = False,
        directory=None,
        fmt: str = "%.12g",
    ) -> Path:
        """Export concentration profiles ``C(t)`` to a single-header CSV file."""
        from .export import export_concentrations

        return export_concentrations(
            self,
            path,
            dataset=dataset,
            normalise=normalise,
            include_irf=include_irf,
            include_artifact=include_artifact,
            metadata=metadata,
            timestamp=timestamp,
            write_summary=write_summary,
            directory=directory,
            fmt=fmt,
        )

    @property
    def fitted_surface(self) -> np.ndarray:
        """Reconstructed 2D fitted surface ``C @ S.T`` of shape ``(Nd, Np)``."""
        from .export import compute_surface_matrix

        return compute_surface_matrix(self, "fit")[1]

    @property
    def data_surface(self) -> np.ndarray:
        """Fitted-window 2D data surface ``C @ S.T + R`` of shape ``(Nd, Np)``."""
        from .export import compute_surface_matrix

        return compute_surface_matrix(self, "data")[1]

    def export_surface(
        self,
        path=None,
        *,
        kind: str = "fit",
        dataset=None,
        surface_format: str = "csv",
        include_artifact: bool = True,
        weighted_residuals: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        write_summary: bool = False,
        directory=None,
        fmt: str = "%.12g",
    ) -> Path:
        """Export one 2D surface (``data``, ``fit``, or ``residuals``) as CSV/TSV or PDAT."""
        from .export import export_surface

        return export_surface(
            self,
            path,
            kind=kind,
            dataset=dataset,
            surface_format=surface_format,
            include_artifact=include_artifact,
            weighted_residuals=weighted_residuals,
            metadata=metadata,
            timestamp=timestamp,
            write_summary=write_summary,
            directory=directory,
            fmt=fmt,
        )

    def export_surfaces(
        self,
        directory=None,
        *,
        dataset=None,
        surface_format: str = "csv",
        as_zip: bool = False,
        zip_path=None,
        keep_files: bool = False,
        stem_override: str | None = None,
        include_artifact: bool = True,
        weighted_residuals: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        bleach_result=None,
        fmt: str = "%.12g",
    ):
        """Export all 3 surfaces (``data``, ``fit``, ``residuals``) + ``.txt`` summary."""
        from .export import export_surfaces

        return export_surfaces(
            self,
            directory,
            dataset=dataset,
            surface_format=surface_format,
            as_zip=as_zip,
            zip_path=zip_path,
            keep_files=keep_files,
            stem_override=stem_override,
            include_artifact=include_artifact,
            weighted_residuals=weighted_residuals,
            metadata=metadata,
            timestamp=timestamp,
            bleach_result=bleach_result,
            fmt=fmt,
        )

    def export_summary(
        self,
        path=None,
        *,
        dataset=None,
        timestamp: str | None = None,
        bleach_result=None,
        directory=None,
    ) -> Path:
        """Export the companion human-readable ``.txt`` fit report."""
        from .export import export_fit_summary

        return export_fit_summary(
            self,
            path,
            dataset=dataset,
            timestamp=timestamp,
            bleach_result=bleach_result,
            directory=directory,
        )

    def export_results(
        self,
        directory=None,
        *,
        dataset=None,
        recover_gsb: bool = False,
        S_abs=None,
        bleach_result=None,
        gs_spectrum=None,
        em_spectrum=None,
        gs_scale="auto",
        em_scale="auto",
        gs_method="positivity",
        gs_stoichiometry=None,
        emissive_mask=None,
        apply_se_correction: bool = True,
        clip_negative: bool = False,
        allow_das: bool = False,
        normalise_concentrations: bool = False,
        include_irf: bool = True,
        include_artifact: bool = False,
        include_surfaces: bool = True,
        surface_format: str = "csv",
        include_artifact_in_surfaces: bool = True,
        weighted_residuals: bool = False,
        as_zip: bool = False,
        zip_path=None,
        keep_files: bool = False,
        stem_override: str | None = None,
        metadata: bool = False,
        timestamp: str | None = None,
        fmt: str = "%.12g",
    ):
        """Export spectra, concentrations, 2D surfaces, and summary TXT (or single ``.zip``)."""
        from .export import export_fit_results

        return export_fit_results(
            self,
            directory,
            dataset=dataset,
            recover_gsb=recover_gsb,
            S_abs=S_abs,
            bleach_result=bleach_result,
            gs_spectrum=gs_spectrum,
            em_spectrum=em_spectrum,
            gs_scale=gs_scale,
            em_scale=em_scale,
            gs_method=gs_method,
            gs_stoichiometry=gs_stoichiometry,
            emissive_mask=emissive_mask,
            apply_se_correction=apply_se_correction,
            clip_negative=clip_negative,
            allow_das=allow_das,
            normalise_concentrations=normalise_concentrations,
            include_irf=include_irf,
            include_artifact=include_artifact,
            include_surfaces=include_surfaces,
            surface_format=surface_format,
            include_artifact_in_surfaces=include_artifact_in_surfaces,
            weighted_residuals=weighted_residuals,
            as_zip=as_zip,
            zip_path=zip_path,
            keep_files=keep_files,
            stem_override=stem_override,
            metadata=metadata,
            timestamp=timestamp,
            fmt=fmt,
        )

    def to_python_script(self, dataset=None, **kwargs) -> str:
        """Generate a standalone executable Python script reproducing this fit."""
        from .script_export import to_python_script

        return to_python_script(self, dataset=dataset, **kwargs)

    def export_script(self, path, dataset=None, **kwargs) -> Path:
        """Write a reproducible Python script for this fit to ``path``."""
        from .script_export import export_python_script

        return export_python_script(self, path, dataset=dataset, **kwargs)


class LoadedJointFit:
    """A reopened joint multi-dataset fit from a ``.prfit`` (format v2) session."""

    def __init__(self, meta: dict, arrays: dict):
        self.meta = meta
        self._arrays = arrays
        top_names = set(_JOINT_ARRAY_FIELDS)
        for name, value in arrays.items():
            if name in top_names:
                setattr(self, name, value)
        if isinstance(meta.get("fixed_spectra_info"), dict):
            meta["fixed_spectra_info"] = {int(k): v for k, v in meta["fixed_spectra_info"].items()}
        if isinstance(meta.get("zero_windows"), dict):
            meta["zero_windows"] = {int(k): v for k, v in meta["zero_windows"].items()}
        sh_refs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for k in arrays:
            if k.startswith("ref_x_"):
                idx_s = k[len("ref_x_") :]
                y_key = f"ref_y_{idx_s}"
                if y_key in arrays:
                    sh_refs[int(idx_s)] = (np.asarray(arrays[k], dtype=float), np.asarray(arrays[y_key], dtype=float))
        self.reference_spectra = sh_refs or None

        sub_metas = list(meta.get("datasets") or [])
        sub_fits: list[LoadedFit] = []
        for i, sub_meta in enumerate(sub_metas):
            prefix = f"ds{i}_"
            sub_arrays = {
                k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)
            }
            sub_fits.append(LoadedFit(sub_meta, sub_arrays))
        self.datasets = sub_fits
        self.labels = list(meta.get("labels") or [f"dataset_{i + 1}" for i in range(len(sub_fits))])
        self.c0_list = [np.asarray(c, dtype=float) for c in (meta.get("c0_list") or [])]

    def __getattr__(self, name):
        if name in self.meta:
            return self.meta[name]
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    def __len__(self) -> int:
        return len(self.datasets)

    def __getitem__(self, idx):
        return self.datasets[idx]

    def __iter__(self):
        return iter(self.datasets)

    def __repr__(self) -> str:
        kind = self.meta.get("model_type", "?")
        mode = self.meta.get("spectra_mode", "independent")
        return f"LoadedJointFit({kind}, {len(self.datasets)} dataset(s), mode={mode!r})"

    @property
    def converged(self) -> bool:
        return bool((self.meta.get("report") or {}).get("converged", False))

    @property
    def statistic(self):
        return _statistic_from_meta(self.meta.get("statistic"))

    @property
    def n_infinite(self) -> int:
        return int(np.count_nonzero(~np.isfinite(getattr(self, "taus", []))))

    @property
    def spectra_kind(self) -> str:
        return {"Parallel": "DAS", "Sequential": "EAS", "Target": "SAS"}.get(
            str(self.meta.get("model_type", "")), "spectra"
        )

    @property
    def n_kinetic(self) -> int:
        n = int(self.meta.get("n_components", 0) or 0)
        if n > 0:
            return n
        return self.datasets[0].n_kinetic if self.datasets else len(getattr(self, "taus", []))

    def species_labels(self) -> list[str]:
        if self.datasets:
            return self.datasets[0].species_labels()
        n = self.n_kinetic
        return [chr(ord("A") + i) for i in range(n)] if n <= 26 else [f"S{i + 1}" for i in range(n)]

    def as_species_args(self, dataset_index: int | None = None):
        if dataset_index is not None:
            return self.datasets[int(dataset_index)].as_species_args()
        if str(self.meta.get("spectra_mode", "")) == "shared" and getattr(self, "S", None) is not None:
            return (
                np.asarray(self.S)[:, : self.n_kinetic],
                np.asarray(self.taus),
                np.asarray(self.tau_err),
                np.asarray(self.is_fixed, dtype=bool),
                str(self.meta.get("model_type", "")),
            )
        if len(self.datasets) == 1:
            return self.datasets[0].as_species_args()
        raise ValueError(
            "Joint fit has independent spectra per dataset (spectra_mode='independent'); "
            "pass dataset_index=0..M-1."
        )

    def summary(self) -> str:
        from ..helpers import format_lifetime

        mode = self.meta.get("spectra_mode", "independent")
        lines = [
            f"Joint {self.meta.get('model_type')} fit across {len(self.datasets)} dataset(s) "
            f"[{mode}], {self.n_kinetic} component(s)"
        ]
        report = self.meta.get("report")
        if report:
            head = "converged" if report["converged"] else "DID NOT CONVERGE"
            lines.append(f"{head} ({report['method']}): {report['message']}")
        taus = np.atleast_1d(getattr(self, "taus", []))
        errs = np.atleast_1d(getattr(self, "tau_err", np.full(len(taus), np.nan)))
        fixed = np.atleast_1d(getattr(self, "is_fixed", np.zeros(len(taus), bool)))
        for i, tau in enumerate(taus):
            flag = " (fixed)" if bool(fixed[i]) else ""
            err = errs[i] if i < errs.size else np.nan
            if np.isfinite(err):
                lines.append(f"  tau{i + 1} = {format_lifetime(tau)} +/- {err:.3g}{flag}")
            else:
                lines.append(f"  tau{i + 1} = {format_lifetime(tau)}{flag}")
        etas = getattr(self, "etas", None)
        eta_err = getattr(self, "eta_err", None)
        if etas is not None:
            for d, lbl in enumerate(self.labels):
                ee = float(eta_err[d]) if (eta_err is not None and d < len(eta_err)) else np.nan
                e_str = f"{float(etas[d]):.4g}" + (f" +/- {ee:.3g}" if np.isfinite(ee) else "")
                lines.append(f"  [{d + 1}] {lbl}: eta={e_str}")
        stat = self.meta.get("statistic")
        if stat:
            lines.append(f"  {stat['kind']} = {stat['value']:.5g}")
        from ..results.fits import _format_constraints_summary_lines

        if str(mode) == "shared":
            lines.extend(_format_constraints_summary_lines(self))
        else:
            for d, sub in enumerate(self.datasets):
                lbl = self.labels[d] if d < len(self.labels) else f"dataset_{d + 1}"
                lines.extend(_format_constraints_summary_lines(sub, prefix=f"  [{lbl}] "))
        return "\n".join(lines)

    def format_report(self, *, datasets=None, timestamp: str | None = None, bleach_result=None) -> str:
        from .export import format_fit_report

        return format_fit_report(
            self, dataset=datasets, timestamp=timestamp, bleach_result=bleach_result
        )

    def export_summary(
        self, path=None, *, datasets=None, timestamp: str | None = None, bleach_result=None, directory=None
    ) -> Path:
        from .export import export_fit_summary

        return export_fit_summary(
            self,
            path,
            dataset=datasets,
            timestamp=timestamp,
            bleach_result=bleach_result,
            directory=directory,
        )

    def export_results(self, directory=None, *, datasets=None, **kwargs):
        from .export import export_fit_results

        return export_fit_results(self, directory, dataset=datasets, **kwargs)

    def export_spectra(
        self,
        path=None,
        *,
        datasets=None,
        combined: bool | None = None,
        as_zip: bool = False,
        **kwargs,
    ):
        """Export DAS/EAS/SAS spectra across all datasets (combined CSV, folder, or ``.zip``)."""
        from .export import export_spectra

        return export_spectra(
            self,
            path,
            datasets=datasets,
            combined=combined,
            as_zip=as_zip,
            **kwargs,
        )

    def plot_spectra(self, datasets=None, *, layout: str = "horizontal", **kwargs):
        """Plot DAS/EAS/SAS across all datasets side-by-side or stacked."""
        from ..plot.joint import plot_joint_spectra

        return plot_joint_spectra(self, datasets, layout=layout, **kwargs)

    def to_python_script(self, datasets=None, **kwargs) -> str:
        from .script_export import to_python_script

        return to_python_script(self, dataset=datasets, **kwargs)

    def export_script(self, path, datasets=None, **kwargs) -> Path:
        from .script_export import export_python_script

        return export_python_script(self, path, dataset=datasets, **kwargs)


def load_fit(path) -> LoadedFit | LoadedJointFit:
    """Reopen a ``.prfit`` file.

    Raises
    ------
    ValueError
        If the file was written by a newer, incompatible format version. A
        silently mis-read session would be worse than a refusal.
    """
    target = Path(path)
    with np.load(target, allow_pickle=False) as data:
        if "meta" not in data:
            raise ValueError(f"{target} is not a PyRATE-TA fit session (no metadata)")
        meta = json.loads(str(data["meta"]))
        arrays = {key: data[key] for key in data.files if key != "meta"}

    version = int(meta.get("format_version", 0))
    if version > FORMAT_VERSION:
        raise ValueError(
            f"{target} was written by a newer PyRATE-TA (format {version}; this build reads "
            f"{FORMAT_VERSION}). Update PyRATE-TA to open it."
        )
    if meta.get("is_joint"):
        logger.info(
            "Loaded joint fit session %s (%s, %d dataset(s))",
            target.name,
            meta.get("model_type"),
            len(meta.get("datasets") or []),
        )
        return LoadedJointFit(meta, arrays)
    logger.info("Loaded fit session %s (%s)", target.name, meta.get("model_type"))
    return LoadedFit(meta, arrays)


def default_session_path(fit, directory=None) -> Path:
    """Where a session is written when nobody chooses: beside the dataset.

    ``scan.pdat`` gives ``scan_fit.prfit``. With no source (an array fit) the
    name falls back to ``pyrate_fit.prfit`` in ``directory`` or the working
    directory.
    """
    if hasattr(fit, "datasets"):
        first_src = next(
            (getattr(sub, "source", None) for sub in fit.datasets if getattr(sub, "source", None)),
            None,
        )
        if first_src:
            base = Path(first_src)
            return base.with_name(f"{base.stem}_joint_fit{_SUFFIX}")
        return Path(directory or Path.cwd()) / f"pyrate_joint_fit{_SUFFIX}"
    source = getattr(fit, "source", None)
    if source:
        base = Path(source)
        return base.with_name(f"{base.stem}_fit{_SUFFIX}")
    return Path(directory or Path.cwd()) / f"pyrate_fit{_SUFFIX}"
