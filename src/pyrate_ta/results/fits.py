"""Fit result objects and the linearised uncertainty estimate.

A result carries enough to reproduce itself: the model identity, the initial
guesses, the bounds, the fixed/free mask, the delay and probe ranges actually
fitted (clipping changes what the fit saw), the solver's report and the
statistic. **A lifetime without its uncertainty and its fixed/free flag is not
a result**, so ``tau_err`` and ``is_fixed`` travel with every lifetime.

Uncertainties are 1-sigma from the linearised covariance at the optimum. They
are conditional on the model being right: a three-component fit of
two-component data can return small uncertainties on three meaningless
lifetimes. Fixed parameters get ``nan``, never a small number that might read
as precision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from ..log import get_logger

logger = get_logger(__name__)


def _format_constraints_summary_lines(fit: Any, prefix: str = "  ") -> list[str]:
    """Concise summary lines for pinned reference spectra, zero windows, and sign masks."""
    lines: list[str] = []
    meta = getattr(fit, "meta", None) if not hasattr(fit, "fixed_spectra_info") else None
    fs_info = getattr(fit, "fixed_spectra_info", None)
    if fs_info is None and isinstance(meta, dict):
        fs_info = meta.get("fixed_spectra_info")
    zw = getattr(fit, "zero_windows", None)
    if zw is None and isinstance(meta, dict):
        zw = meta.get("zero_windows")
    sm = getattr(fit, "sign_mask", None)
    if sm is None and isinstance(meta, dict):
        sm = meta.get("sign_mask")

    if fs_info:
        for k_raw in sorted(fs_info.keys(), key=lambda x: int(x)):
            entry = fs_info[k_raw]
            sp_lbl = entry.get("species_label") or f"S{int(k_raw) + 1}"
            ref_lbl = entry.get("label")
            lbl_part = f" [{ref_lbl}]" if ref_lbl else ""
            sc_mode = entry.get("scale_mode", "free")
            sc_val = entry.get("scale", 1.0)
            sc_err = entry.get("scale_err")
            if sc_mode == "fixed":
                sc_str = f"fixed spectrum, scale={float(sc_val):.4g}"
            elif sc_err is not None and np.isfinite(sc_err):
                sc_str = f"shape-only ({sc_mode}), scale={float(sc_val):.4g} +/- {float(sc_err):.3g}"
            else:
                sc_str = f"shape-only ({sc_mode}), scale={float(sc_val):.4g}"
            coeffs = entry.get("shift_coeffs") or [0.0]
            errs = entry.get("shift_errs") or [None]
            wmode = entry.get("warp_mode", "constant")
            fit_sh = entry.get("fit_shift", False)
            sh_part = ""
            if fit_sh or any(abs(float(c)) > 0 for c in coeffs):
                c0 = float(coeffs[0])
                e0 = errs[0] if errs else None
                e_str = f" +/- {float(e0):.3g}" if (e0 is not None and np.isfinite(e0)) else ""
                w_tag = f", {wmode}" if wmode != "constant" else ""
                sh_part = f", shift={c0:+.4g}{e_str}{w_tag}"
            lines.append(f"{prefix}spectrum {sp_lbl}{lbl_part}: {sc_str}{sh_part}")

    if zw:
        sp_names = fit.species_labels() if hasattr(fit, "species_labels") else []
        zw_parts = []
        for k_raw in sorted(zw.keys(), key=lambda x: int(x)):
            k_i = int(k_raw)
            sp_lbl = sp_names[k_i] if k_i < len(sp_names) else f"S{k_i + 1}"
            wins = ", ".join(f"[{float(a):.4g}, {float(b):.4g}]" for a, b in zw[k_raw])
            zw_parts.append(f"{sp_lbl}: {wins}")
        if zw_parts:
            lines.append(f"{prefix}zero windows: " + "; ".join(zw_parts))

    if sm is not None:
        sm_arr = np.atleast_1d(np.asarray(sm, dtype=int)).ravel()
        if np.any(sm_arr != 0):
            sp_names = fit.species_labels() if hasattr(fit, "species_labels") else []
            sm_parts = []
            for idx, v in enumerate(sm_arr):
                if v == 0:
                    continue
                sp_lbl = sp_names[idx] if idx < len(sp_names) else f"S{idx + 1}"
                sm_parts.append(f"{sp_lbl} {'>= 0' if v > 0 else '<= 0'}")
            lines.append(f"{prefix}sign constraints: " + ", ".join(sm_parts))
    return lines


def _default_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def covariance_from_jacobian(J, residuals, *, weighted: bool, dof: int):
    """Linearised parameter covariance at the optimum.

    Parameters
    ----------
    J : array_like ``(N, n_free)``
        Jacobian of the residual vector with respect to the free parameters, as
        ``scipy.optimize.least_squares`` returns it.
    residuals : array_like
        The residual vector at the optimum (already weighted, if weights were
        used -- that is what the optimiser saw).
    weighted : bool
        With proper ``1/sigma`` weights the residuals are dimensionless and the
        covariance is ``(J^T J)^-1``. Unweighted, it is scaled by the residual
        variance ``SSR/dof``, which assumes the model is correct and the noise
        uniform.
    dof : int
        Degrees of freedom used for that scaling.

    Returns
    -------
    numpy.ndarray or None
        ``(n_free, n_free)``, or ``None`` when the normal matrix is singular --
        in which case the parameters are not determined and no uncertainty
        should be invented for them.
    """
    J = np.atleast_2d(np.asarray(J, dtype=float))
    JTJ = J.T @ J
    try:
        cov = np.linalg.inv(JTJ)
    except np.linalg.LinAlgError:
        logger.warning(
            "The normal matrix is singular: the parameters are not independently "
            "determined and no uncertainties are reported."
        )
        return None
    if not weighted:
        ssr = float(np.dot(residuals, residuals))
        cov = cov * (ssr / dof if dof > 0 else np.nan)
    return cov


@dataclass
class KineticFit:
    """Result of a multi-exponential fit to one or more traces.

    Attributes
    ----------
    taus, tau_err : numpy.ndarray
        Lifetimes and their 1-sigma uncertainties, in the dataset's time unit.
        A fixed lifetime has ``nan`` uncertainty.
    is_fixed : numpy.ndarray of bool
        Per-lifetime fixed/free flag.
    S : numpy.ndarray ``(Np, Nc)``
        Component spectra (amplitudes for a single trace).
    R : numpy.ndarray ``(Nd, Np)``
        Residual matrix.
    model_type : str
        ``"Parallel"`` / ``"Sequential"`` / ``"Target"``; decides whether the
        spectra are DAS, EAS or SAS, and what PyMORGAN prints in the legend.
    """

    taus: np.ndarray
    tau_err: np.ndarray
    is_fixed: np.ndarray
    S: np.ndarray
    R: np.ndarray
    model_type: str
    t: np.ndarray
    probe: np.ndarray | None = None
    C: np.ndarray | None = None
    t0: float = 0.0
    t0_err: float | None = None
    irf_fwhm: float | None = None
    irf_err: float | None = None

    # --- Phase 6: Ground state bleach / absolute spectra -------------------- #
    S_abs: np.ndarray | None = None
    gs_scale: float | np.ndarray | None = None
    em_scale: float | np.ndarray | None = None
    gs_source: str | None = None
    a_min: float | None = None
    a_max: float | None = None
    gs_stoichiometry: np.ndarray | None = None
    bleach_method: str | None = None

    # --- Feature 3: Fixed reference spectra & spectral constraints -------- #
    fixed_spectra_info: dict[int, dict[str, Any]] | None = None
    zero_windows: dict[int, list[tuple[float, float]]] | None = None
    sign_mask: np.ndarray | None = None
    reference_spectra: dict[int, tuple[np.ndarray, np.ndarray]] | None = field(default=None, repr=False)

    # --- reproducibility payload ------------------------------------------- #
    statistic: Any = None
    report: Any = None
    weights: Any = None
    param_names: list[str] = field(default_factory=list)
    initial_params: np.ndarray | None = None
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    covariance: np.ndarray | None = None
    n_components: int = 0
    #: Number of coherent-artefact columns appended to ``C`` (and to ``S``).
    #: They are not kinetic components and carry no lifetime.
    n_artifact: int = 0
    delay_range: tuple[float, float] | None = None
    probe_range: tuple[float, float] | None = None
    t_min: float | None = None
    detector: int = 0
    source: str | None = None
    sorted_by_lifetime: bool = False
    permutation: np.ndarray | None = None
    settings: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=_default_timestamp)

    # ------------------------------------------------------------------ #
    #                              Reading                               #
    # ------------------------------------------------------------------ #
    @property
    def converged(self) -> bool:
        return bool(getattr(self.report, "converged", False))

    @property
    def n_infinite(self) -> int:
        """Number of non-decaying (offset) components."""
        return int(np.count_nonzero(~np.isfinite(self.taus)))

    @property
    def spectra_kind(self) -> str:
        """What this model's amplitude spectra are called: DAS, EAS or SAS.

        On the base class because the name is a property of the model family,
        not of which engine produced the result -- a preview has to be able to
        label its own spectra too.
        """
        return {"Parallel": "DAS", "Sequential": "EAS", "Target": "SAS"}.get(
            str(self.model_type), "spectra"
        )

    @property
    def n_kinetic(self) -> int:
        """Columns of ``C``/``S`` that are kinetic components, artefact aside."""
        total = int(np.shape(self.S)[1]) if self.S is not None else len(self.taus)
        return max(total - int(self.n_artifact), 0)

    @property
    def artifact_spectra(self):
        """Amplitude spectra of the coherent-artefact columns, or ``None``.

        Worth looking at: a fitted artefact that does not look like a
        derivative of the IRF, or that carries amplitude far from time zero, is
        a sign the artefact is absorbing real kinetics.
        """
        if not self.n_artifact or self.S is None:
            return None
        return np.asarray(self.S)[:, self.n_kinetic :]

    def as_species_args(self):
        """The plain-array tuple ``plot_species_spectra`` expects.

        Returns ``(Sfit, Taus, TauErr, isFixTau, modelType)``. Keeping this
        adapter on the PyRATE-TA side is what lets PyMORGAN render a PyRATE-TA fit
        without ever importing ``pyrate_ta``.

        Only the kinetic columns are handed over: an artefact column has no
        lifetime, and passing it would label it with someone else's.
        """
        return (
            np.asarray(self.S)[:, : self.n_kinetic],
            np.asarray(self.taus),
            np.asarray(self.tau_err),
            np.asarray(self.is_fixed, dtype=bool),
            str(self.model_type),
        )

    def species_labels(self) -> list[str]:
        """Names of the species/compartments for DAS/EAS/SAS plots and legends."""
        from ..plot.concentrations import species_labels_for as get_species_labels

        return get_species_labels(self)

    def summary(self) -> str:

        """One-line-per-lifetime summary, with the statistic and convergence.

        How the lifetimes are quoted follows the ``[plots]`` settings
        ``show_uncertainties`` and ``round_uncertainties``, so the summary agrees
        with the legends rather than reporting a different precision.
        """
        try:
            from pymorgan.helpers import format_uncertainty_pair
        except Exception:
            def format_uncertainty_pair(v, e):
                return (f"{v:.4g}", f"{e:.3g}" if np.isfinite(e) else None)

        from ..helpers import format_lifetime
        from ..settings import get_settings

        s = get_settings()
        lines = [
            f"{self.model_type} fit, {self.n_components} component(s)"
            + (f" from {self.source}" if self.source else ""),
            str(self.report) if self.report is not None else "no solver report",
        ]
        for i, (tau, err, fixed) in enumerate(
            zip(self.taus, self.tau_err, self.is_fixed, strict=True)
        ):
            flag = " (fixed)" if fixed else ""
            show = bool(s.show_uncertainties) and np.isfinite(err)
            if not np.isfinite(tau):
                lines.append(f"  tau{i + 1} = inf (non-decaying){flag}")
            elif show and s.round_uncertainties:
                value, error = format_uncertainty_pair(tau, err)
                # If large error rounded a non-zero lifetime down to 0, preserve lifetime value
                if abs(tau) > 0 and value == "0":
                    lines.append(f"  tau{i + 1} = {format_lifetime(tau)} +/- {err:.3g}{flag}")
                else:
                    lines.append(f"  tau{i + 1} = {value} +/- {error}{flag}")
            elif show:
                lines.append(f"  tau{i + 1} = {format_lifetime(tau)} +/- {err:.3g}{flag}")
            else:
                lines.append(f"  tau{i + 1} = {format_lifetime(tau)}{flag}")
        if self.t0_err is not None:
            lines.append(f"  t0 = {self.t0:.4g} +/- {self.t0_err:.3g}")
        if self.irf_fwhm is not None and self.irf_err is not None:
            lines.append(f"  IRF FWHM = {self.irf_fwhm:.4g} +/- {self.irf_err:.3g}")
        if self.statistic is not None:
            lines.append(f"  {self.statistic}")
        lines.extend(_format_constraints_summary_lines(self))
        if self.sorted_by_lifetime:
            lines.append("  (components sorted by lifetime; spectra reordered to match)")
        return "\n".join(lines)

    def log_summary(self) -> None:
        """Send :meth:`summary` to the ``pyrate`` logger at info level."""
        logger.info("%s", self.summary())

    # ------------------------------------------------------------------ #
    #                             Exporting                              #
    # ------------------------------------------------------------------ #
    def format_report(
        self,
        *,
        dataset: Any = None,
        timestamp: str | None = None,
        bleach_result: Any = None,
    ) -> str:
        """Format a detailed terminal-style fit report string."""
        from ..io.export import format_fit_report

        return format_fit_report(
            self, dataset=dataset, timestamp=timestamp, bleach_result=bleach_result
        )

    def export_spectra(
        self,
        path=None,
        *,
        dataset: Any = None,
        recover_gsb: bool = False,
        S_abs: Any = None,
        bleach_result: Any = None,
        gs_spectrum: Any = None,
        em_spectrum: Any = None,
        gs_scale: float | str | None = "auto",
        em_scale: float | np.ndarray | str | None = "auto",
        gs_method: str = "positivity",
        gs_stoichiometry: Any = None,
        emissive_mask: Any = None,
        apply_se_correction: bool = True,
        clip_negative: bool = False,
        allow_das: bool = False,
        include_artifact: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        write_summary: bool = False,
        directory=None,
        fmt: str = "%.12g",
    ):
        """Export DAS/EAS/SAS spectra to a single-header CSV file."""
        from ..io.export import export_spectra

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
        dataset: Any = None,
        normalise: bool = False,
        include_irf: bool = True,
        include_artifact: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        write_summary: bool = False,
        directory=None,
        fmt: str = "%.12g",
    ):
        """Export concentration profiles ``C(t)`` to a single-header CSV file."""
        from ..io.export import export_concentrations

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
        from ..io.export import compute_surface_matrix

        return compute_surface_matrix(self, "fit")[1]

    @property
    def data_surface(self) -> np.ndarray:
        """Fitted-window 2D data surface ``C @ S.T + R`` of shape ``(Nd, Np)``."""
        from ..io.export import compute_surface_matrix

        return compute_surface_matrix(self, "data")[1]

    def export_surface(
        self,
        path=None,
        *,
        kind: str = "fit",
        dataset: Any = None,
        surface_format: str = "csv",
        include_artifact: bool = True,
        weighted_residuals: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        write_summary: bool = False,
        directory=None,
        fmt: str = "%.12g",
    ):
        """Export one 2D surface (``data``, ``fit``, or ``residuals``) as CSV/TSV or PDAT."""
        from ..io.export import export_surface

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
        dataset: Any = None,
        surface_format: str = "csv",
        as_zip: bool = False,
        zip_path=None,
        keep_files: bool = False,
        stem_override: str | None = None,
        include_artifact: bool = True,
        weighted_residuals: bool = False,
        metadata: bool = False,
        timestamp: str | None = None,
        bleach_result: Any = None,
        fmt: str = "%.12g",
    ):
        """Export all 3 surfaces (``data``, ``fit``, ``residuals``) + ``.txt`` summary."""
        from ..io.export import export_surfaces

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
        dataset: Any = None,
        timestamp: str | None = None,
        bleach_result: Any = None,
        directory=None,
    ):
        """Export the companion human-readable ``.txt`` fit report."""
        from ..io.export import export_fit_summary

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
        dataset: Any = None,
        recover_gsb: bool = False,
        S_abs: Any = None,
        bleach_result: Any = None,
        gs_spectrum: Any = None,
        em_spectrum: Any = None,
        gs_scale: float | str | None = "auto",
        em_scale: float | np.ndarray | str | None = "auto",
        gs_method: str = "positivity",
        gs_stoichiometry: Any = None,
        emissive_mask: Any = None,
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
        from ..io.export import export_fit_results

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
        from ..io.script_export import to_python_script

        return to_python_script(self, dataset=dataset, **kwargs)

    def export_script(self, path, dataset=None, **kwargs):
        """Write a reproducible Python script for this fit to ``path``."""
        from ..io.script_export import export_python_script

        return export_python_script(self, path, dataset=dataset, **kwargs)


@dataclass
class GlobalFit(KineticFit):
    """Global-analysis result: shared lifetimes, one spectrum per component.

    The spectra are DAS for a parallel model and EAS for a sequential one --
    which of the two is recorded in :attr:`model_type`, because the distinction
    is what the legend and the interpretation hang on (see
    :attr:`KineticFit.spectra_kind`).
    """


@dataclass
class TargetFit(GlobalFit):
    """Target-analysis result, adding the scheme and its rate matrix.

    The rates of a branched scheme are generally **not** identifiable from a
    single dataset even when the fit is perfect: the data fix the column space
    of ``C``, and several rate sets can span it. :attr:`eigenvalues` is what the
    data actually determine, and it is stored alongside the rates for that
    reason.
    """

    scheme_key: str | None = None
    scheme_label: str | None = None
    #: The scheme in its own notation, so a saved fit reopens as editable text.
    scheme_text: str | None = None
    K: np.ndarray | None = None
    eigenvalues: np.ndarray | None = None

    def summary(self) -> str:
        head = super().summary()
        if self.scheme_label:
            head += f"\n  scheme: {self.scheme_label}"
            head += "\n  (branched schemes are not generally identifiable from one dataset;"
            head += " the eigenvalues are what the data determine)"
        return head
