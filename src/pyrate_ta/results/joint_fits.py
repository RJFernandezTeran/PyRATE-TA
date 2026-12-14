"""Joint multi-dataset global and target fit result objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..log import get_logger
from .fits import KineticFit, _default_timestamp, _format_constraints_summary_lines

logger = get_logger(__name__)


def sandwich_covariance_from_jacobian(
    J: np.ndarray,
    variance_vec: np.ndarray,
) -> np.ndarray | None:
    """Huber-White / GLS sandwich covariance ``(J^T J)^-1 (J^T V J) (J^T J)^-1``.

    Avoids materialising an ``N_tot x N_tot`` diagonal matrix by weighting rows
    in-place via ``J * v[:, None]``. Returns ``None`` if ``J^T J`` is singular.
    """
    J_arr = np.atleast_2d(np.asarray(J, dtype=float))
    v = np.asarray(variance_vec, dtype=float).ravel()
    if J_arr.shape[0] != v.size:
        raise ValueError(
            f"Jacobian rows ({J_arr.shape[0]}) do not match variance vector length ({v.size})"
        )
    JTJ = J_arr.T @ J_arr
    try:
        inv_JTJ = np.linalg.inv(JTJ)
    except np.linalg.LinAlgError:
        logger.warning(
            "Joint normal matrix is singular: parameters are not independently determined "
            "and no joint uncertainties are reported."
        )
        return None
    meat = (J_arr * v[:, None]).T @ J_arr
    cov = inv_JTJ @ meat @ inv_JTJ
    return 0.5 * (cov + cov.T)


def _format_tau_line(
    label: str,
    tau: float,
    err: float,
    fixed: bool,
    *,
    show_uncertainties: bool,
    round_uncertainties: bool,
    format_lifetime,
    format_uncertainty_pair,
) -> str:
    flag = " (fixed)" if fixed else ""
    show = bool(show_uncertainties) and np.isfinite(err)
    if not np.isfinite(tau):
        return f"  {label} = inf (non-decaying){flag}"
    if show and round_uncertainties:
        val, err_s = format_uncertainty_pair(tau, err)
        if abs(tau) > 0 and val == "0":
            return f"  {label} = {format_lifetime(tau)} +/- {err:.3g}{flag}"
        return f"  {label} = {val} +/- {err_s}{flag}"
    if show:
        return f"  {label} = {format_lifetime(tau)} +/- {err:.3g}{flag}"
    return f"  {label} = {format_lifetime(tau)}{flag}"


@dataclass
class JointGlobalFit:
    """Result of a joint multi-dataset global fit (DAS or EAS).

    Each dataset entry ``d`` is available via ``fit[d]`` (a complete
    :class:`GlobalFit` or :class:`TargetFit` whose ``C @ S.T`` reconstructs that
    dataset's fitted surface). When ``spectra_mode="shared"``, the canonical
    shared species spectra live in ``fit.S`` with per-dataset excitation
    multipliers ``fit.etas``.
    """

    taus: np.ndarray
    tau_err: np.ndarray
    is_fixed: np.ndarray
    model_type: str
    spectra_mode: str = "independent"
    datasets: list[KineticFit] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    c0_list: list[np.ndarray] = field(default_factory=list)

    # Shared-spectra payload (None when spectra_mode="independent")
    S: np.ndarray | None = None
    probe: np.ndarray | None = None
    S_abs: np.ndarray | None = None
    gs_scale: float | np.ndarray | None = None
    em_scale: float | np.ndarray | None = None
    gs_source: str | None = None
    a_min: float | None = None
    a_max: float | None = None
    gs_stoichiometry: np.ndarray | None = None
    bleach_method: str | None = None
    etas: np.ndarray | None = None
    eta_err: np.ndarray | None = None
    eta_is_fixed: np.ndarray | None = None

    # Per-dataset IRF and balancing bookkeeping
    t0s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    t0_errs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    t0_mode: str = "fixed"
    irf_fwhms: list[float | None] = field(default_factory=list)
    irf_errs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    irf_mode: str = "fixed"
    dataset_weights: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=float))
    alpha_equalize: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=float))
    estimated_sigmas: np.ndarray | None = None
    balance_mode: str = "none"
    equalize_dataset_weights: bool = True

    # Reproducibility payload
    statistic: Any = None
    report: Any = None
    param_names: list[str] = field(default_factory=list)
    initial_params: np.ndarray | None = None
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    covariance: np.ndarray | None = None
    n_components: int = 0
    sorted_by_lifetime: bool = False
    permutation: np.ndarray | None = None
    fixed_spectra_info: dict[int, dict[str, Any]] | None = None
    zero_windows: dict[int, list[tuple[float, float]]] | None = None
    sign_mask: np.ndarray | None = None
    reference_spectra: dict[int, tuple[np.ndarray, np.ndarray]] | None = field(default=None, repr=False)
    settings: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=_default_timestamp)

    def __len__(self) -> int:
        return len(self.datasets)

    def __getitem__(self, idx):
        return self.datasets[idx]

    def __iter__(self):
        return iter(self.datasets)

    @property
    def converged(self) -> bool:
        return bool(getattr(self.report, "converged", False))

    @property
    def n_infinite(self) -> int:
        return int(np.count_nonzero(~np.isfinite(self.taus)))

    @property
    def spectra_kind(self) -> str:
        return {"Parallel": "DAS", "Sequential": "EAS", "Target": "SAS"}.get(
            str(self.model_type), "spectra"
        )

    @property
    def n_kinetic(self) -> int:
        if self.n_components:
            return int(self.n_components)
        if self.datasets:
            return int(self.datasets[0].n_kinetic)
        return int(len(self.taus))

    def species_labels(self) -> list[str]:
        if self.datasets:
            return self.datasets[0].species_labels()
        n = self.n_kinetic
        if n <= 26:
            return [chr(ord("A") + i) for i in range(n)]
        return [f"S{i + 1}" for i in range(n)]

    def as_species_args(self, dataset_index: int | None = None):
        """Plain-array tuple ``(Sfit, Taus, TauErr, isFixTau, modelType)`` for PyMORGAN."""
        if dataset_index is not None:
            return self.datasets[int(dataset_index)].as_species_args()
        if self.spectra_mode == "shared" and self.S is not None:
            return (
                np.asarray(self.S)[:, : self.n_kinetic],
                np.asarray(self.taus),
                np.asarray(self.tau_err),
                np.asarray(self.is_fixed, dtype=bool),
                str(self.model_type),
            )
        if len(self.datasets) == 1:
            return self.datasets[0].as_species_args()
        raise ValueError(
            "Joint fit has independent spectra per dataset (spectra_mode='independent'); "
            "pass dataset_index=0..M-1 or call fit[i].as_species_args()."
        )

    def summary(self) -> str:
        try:
            from pymorgan.helpers import format_uncertainty_pair
        except Exception:

            def format_uncertainty_pair(v, e):
                return (f"{v:.4g}", f"{e:.3g}" if np.isfinite(e) else None)

        from ..helpers import format_lifetime
        from ..settings import get_settings

        s = get_settings()
        m_ds = len(self.datasets)
        mode_desc = "shared spectra" if self.spectra_mode == "shared" else "independent spectra"
        lines = [
            f"Joint {self.model_type} fit across {m_ds} dataset(s) "
            f"[{mode_desc}], {self.n_components} component(s)",
            str(self.report) if self.report is not None else "no solver report",
        ]
        for i, (tau, err, fixed) in enumerate(
            zip(self.taus, self.tau_err, self.is_fixed, strict=True)
        ):
            lines.append(
                _format_tau_line(
                    f"tau{i + 1}",
                    float(tau),
                    float(err),
                    bool(fixed),
                    show_uncertainties=bool(s.show_uncertainties),
                    round_uncertainties=bool(s.round_uncertainties),
                    format_lifetime=format_lifetime,
                    format_uncertainty_pair=format_uncertainty_pair,
                )
            )
        for d in range(m_ds):
            lbl = self.labels[d] if d < len(self.labels) else f"dataset_{d + 1}"
            parts: list[str] = []
            if self.etas is not None and d < self.etas.size:
                e_val = float(self.etas[d])
                e_err = float(self.eta_err[d]) if self.eta_err is not None else np.nan
                e_fix = bool(self.eta_is_fixed[d]) if self.eta_is_fixed is not None else False
                if e_fix:
                    parts.append(f"eta={e_val:.4g} (fixed)")
                elif np.isfinite(e_err):
                    parts.append(f"eta={e_val:.4g} +/- {e_err:.3g}")
                else:
                    parts.append(f"eta={e_val:.4g}")
            if d < self.t0s.size:
                t0_e = float(self.t0_errs[d]) if d < self.t0_errs.size else np.nan
                if np.isfinite(t0_e):
                    parts.append(f"t0={float(self.t0s[d]):.4g} +/- {t0_e:.3g}")
                else:
                    parts.append(f"t0={float(self.t0s[d]):.4g}")
            if d < len(self.irf_fwhms) and self.irf_fwhms[d] is not None:
                irf_e = float(self.irf_errs[d]) if d < self.irf_errs.size else np.nan
                if np.isfinite(irf_e):
                    parts.append(f"IRF={float(self.irf_fwhms[d]):.4g} +/- {irf_e:.3g}")
                else:
                    parts.append(f"IRF={float(self.irf_fwhms[d]):.4g}")
            sub_stat = getattr(self.datasets[d], "statistic", None)
            if sub_stat is not None:
                parts.append(f"{sub_stat.kind}={sub_stat.value:.4g}")
            lines.append(f"  [{d + 1}] {lbl}: " + ", ".join(parts))
        if self.statistic is not None:
            lines.append(f"  {self.statistic}")
        if self.spectra_mode == "shared":
            lines.extend(_format_constraints_summary_lines(self))
        else:
            for d, sub in enumerate(self.datasets):
                lbl = self.labels[d] if d < len(self.labels) else f"dataset_{d + 1}"
                lines.extend(_format_constraints_summary_lines(sub, prefix=f"  [{lbl}] "))
        if self.sorted_by_lifetime:
            lines.append("  (components sorted by lifetime; spectra reordered to match)")
        return "\n".join(lines)

    def log_summary(self) -> None:
        logger.info("%s", self.summary())

    def save(self, path=None) -> Path:
        """Save this joint fit session to a ``.prfit`` file."""
        from ..io.session import default_session_path, save_fit

        target = path if path is not None else default_session_path(self)
        return save_fit(target, self)

    def format_report(
        self,
        *,
        datasets: Any = None,
        timestamp: str | None = None,
        bleach_result: Any = None,
    ) -> str:
        from ..io.export import format_fit_report

        return format_fit_report(
            self, dataset=datasets, timestamp=timestamp, bleach_result=bleach_result
        )

    def export_summary(
        self,
        path=None,
        *,
        datasets: Any = None,
        timestamp: str | None = None,
        bleach_result: Any = None,
        directory=None,
    ):
        from ..io.export import export_fit_summary

        return export_fit_summary(
            self,
            path,
            dataset=datasets,
            timestamp=timestamp,
            bleach_result=bleach_result,
            directory=directory,
        )

    def export_results(self, directory=None, *, datasets: Any = None, **kwargs):
        from ..io.export import export_fit_results

        return export_fit_results(self, directory, dataset=datasets, **kwargs)

    def export_spectra(
        self,
        path=None,
        *,
        datasets: Any = None,
        combined: bool | None = None,
        as_zip: bool = False,
        **kwargs,
    ):
        """Export DAS/EAS/SAS spectra across all datasets (combined CSV, folder, or ``.zip``)."""
        from ..io.export import export_spectra

        return export_spectra(
            self,
            path,
            datasets=datasets,
            combined=combined,
            as_zip=as_zip,
            **kwargs,
        )

    def plot_spectra(self, datasets: Any = None, *, layout: str = "horizontal", **kwargs):
        """Plot DAS/EAS/SAS across all datasets side-by-side or stacked."""
        from ..plot.joint import plot_joint_spectra

        return plot_joint_spectra(self, datasets, layout=layout, **kwargs)

    def to_python_script(self, datasets: Any = None, **kwargs) -> str:
        from ..io.script_export import to_python_script

        return to_python_script(self, dataset=datasets, **kwargs)

    def export_script(self, path, datasets: Any = None, **kwargs):
        from ..io.script_export import export_python_script

        return export_python_script(self, path, dataset=datasets, **kwargs)


@dataclass
class JointTargetFit(JointGlobalFit):
    """Joint multi-dataset target analysis over a compartmental K-matrix scheme."""

    scheme_key: str | None = None
    scheme_label: str | None = None
    scheme_text: str | None = None
    K: np.ndarray | None = None
    eigenvalues: np.ndarray | None = None
    identifiable: bool | None = None
    unidentified_params: list[str] = field(default_factory=list)

    def summary(self) -> str:
        head = super().summary()
        extra: list[str] = []
        if self.scheme_label:
            extra.append(f"  scheme: {self.scheme_label}")
        if self.identifiable is True:
            extra.append("  identifiability: all free rate parameters locally identified")
        elif self.identifiable is False:
            bad = ", ".join(self.unidentified_params) if self.unidentified_params else "rate matrix"
            extra.append(
                f"  WARNING: rate parameters underdetermined / collinear ({bad}); "
                "supply distinct initial populations c0 with shared spectra (spectra_mode='shared') to break symmetry"
            )
        return head + ("\n" + "\n".join(extra) if extra else "")
