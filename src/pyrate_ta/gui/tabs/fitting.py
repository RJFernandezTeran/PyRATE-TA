"""Reading the model out of the GUI, running a fit, and showing the result.

The window is a caller of :mod:`pyrate_ta.fit`, never a prerequisite: everything
here reads widgets, hands plain values to the engine, and puts the answer back
on screen. No fitting logic lives in this module.

Fit limits
----------
When *Restrict fit to display limits* is ticked, the delay and probe windows
currently shown in the plot-controls panel are what gets fitted. The probe
limits are converted from the display unit (nm / cm-1 / eV / THz) back to the
dataset's native unit before they reach the engine, so cutting the data in
whatever unit is on screen does the right thing. Both windows are recorded on
the result, because restricting them changes what the fit saw.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_API", "pyqt6")

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMessageBox,
    QProgressDialog,
    QTableWidgetItem,
)

import pyrate_ta as pr

from ...helpers import format_lifetime, parse_lifetime
from ...log import get_logger
from ..mw_common import _FIT_ONLY_WIDGETS, _TOOLTIPS

logger = get_logger(__name__)


class _FitCancelled(Exception):
    """Raised inside the residual callback when the user presses Cancel."""


class FitTabMixin:
    """Run a fit from the GUI and display it."""

    # ------------------------------------------------------------------ #
    #                            Fit limits                              #
    # ------------------------------------------------------------------ #
    def is_lda_tab_active(self) -> bool:
        """True when the Lifetime Density Analysis tab is currently selected."""
        tabs = getattr(self, "FittingTabWidget", None)
        return bool(tabs is not None and tabs.currentIndex() == 1)

    def active_explorer_result(self):
        """Return the result (LDA or discrete fit) bound to the active analysis tab."""
        if self.is_lda_tab_active():
            return getattr(self, "lda_result", None)
        return getattr(self, "fit_result", None)

    def restrict_to_display(self) -> bool:
        if self.is_lda_tab_active():
            chk = getattr(self, "LDARestrictFitCheckBox", None)
            if chk is not None:
                return bool(chk.isChecked())
        chk = getattr(self, "RestrictFitCheckBox", None)
        return bool(chk is not None and chk.isChecked())

    def fit_limits(self, *, restrict: bool | None = None):
        """``(delay_range, probe_range)`` for the fit, or ``(None, None)``.

        When ``restrict`` (or the active tab's "Restrict fit to display limits"
        checkbox) is unchecked, or when the displayed window spans the entire
        dataset, the full delay range ``(delays.min(), delays.max())`` is
        returned explicitly so ``prepare_dataset`` fits the complete dataset
        rather than silently re-applying ``Settings.time_limits``.
        """
        if self.dataset is None:
            return None, None

        delays = np.asarray(self.dataset.delays, dtype=float)
        full_delays = (float(np.nanmin(delays)), float(np.nanmax(delays)))
        use_restrict = self.restrict_to_display() if restrict is None else bool(restrict)
        if not use_restrict or self.plot_controls is None:
            return full_delays, None

        delay_range = tuple(float(v) for v in self.plot_controls.ylim())
        probe_display = self.plot_controls.xlim()
        probe_native = tuple(float(v) for v in self.plot_controls.probe_to_native(probe_display))
        probe_range = (min(probe_native), max(probe_native))

        probe = np.asarray(self.dataset.probe, dtype=float)
        if delay_range[0] <= full_delays[0] and delay_range[1] >= full_delays[1]:
            delay_range = full_delays
        if probe_range[0] <= np.nanmin(probe) and probe_range[1] >= np.nanmax(probe):
            probe_range = None
        return delay_range, probe_range

    def describe_fit_limits(self) -> str:
        """One line naming what will actually be fitted, for the status bar."""
        delay_range, probe_range = self.fit_limits()
        effective_delay = delay_range
        if self.dataset is not None and effective_delay is not None:
            delays = np.asarray(self.dataset.delays, dtype=float)
            if effective_delay[0] <= np.nanmin(delays) and effective_delay[1] >= np.nanmax(delays):
                effective_delay = None

        if effective_delay is None and probe_range is None:
            return "fitting the whole dataset"
        parts = []
        if effective_delay is not None:
            parts.append(f"delays {effective_delay[0]:.4g} to {effective_delay[1]:.4g}")
        if probe_range is not None:
            parts.append(f"probe {probe_range[0]:.6g} to {probe_range[1]:.6g}")
        return "fitting " + ", ".join(parts)

    def _on_limits_changed(self):
        if self.dataset is not None:
            self.statusBar().showMessage(self.describe_fit_limits(), 4000)

    # ------------------------------------------------------------------ #
    #                        Reading the tables                          #
    # ------------------------------------------------------------------ #
    def _table_value(self, table, row: int, column: int, *, field: str):
        item = table.item(row, column)
        text = "" if item is None else item.text()
        return parse_lifetime(text, field=field)

    def read_lifetimes(self):
        """``(taus, (lbs, ubs), fixed)`` from the component table.

        ``inf`` (in any of its spellings) is a non-decaying component and is
        always fixed. A malformed entry raises with the row named, rather than
        being silently replaced by a default.
        """
        table = self.RateFitTable
        taus, lbs, ubs, fixed = [], [], [], []
        for row in range(table.rowCount()):
            taus.append(self._table_value(table, row, 0, field=f"lifetime in row {row + 1}"))

            # Lower bound (column 1)
            item_lb = table.item(row, 1)
            text_lb = "" if item_lb is None else item_lb.text().strip().replace(",", ".")
            if text_lb:
                try:
                    val_lb = float(text_lb)
                    val_lb = max(1e-5, val_lb)
                except ValueError:
                    val_lb = 1e-5
            else:
                val_lb = 1e-5
            lbs.append(val_lb)

            # Upper bound (column 2)
            item_ub = table.item(row, 2)
            text_ub = "" if item_ub is None else item_ub.text().strip().replace(",", ".")
            if text_ub:
                try:
                    val_ub = float(text_ub)
                except ValueError:
                    val_ub = np.inf
            else:
                val_ub = np.inf
            ubs.append(val_ub)

            item = table.item(row, 3)
            fixed.append(bool(item is not None and item.checkState() == Qt.CheckState.Checked))
        return taus, (lbs, ubs), fixed

    def read_irf(self):
        """``(t0, irf_fwhm, (t0_bounds, irf_bounds), fit_t0, fit_irf)`` from the IRF table and its switch.

        Time zero is read either way: turning the Gaussian IRF off means the
        model is not convolved, not that the delay axis has no origin. Only the
        width is dropped.
        """
        table = self.IRFtable
        convolve = self.GaussianIRFCheckBox.isChecked()

        def value(row, default):
            item = table.item(row, 0)
            try:
                return float(item.text().replace(",", ".")) if item else default
            except ValueError:
                logger.debug("unreadable IRF table entry in row %d", row + 1, exc_info=True)
                return default

        def bound_val(row, col, default):
            item = table.item(row, col)
            if item is None:
                return default
            try:
                txt = item.text().strip().replace(",", ".")
                return float(txt) if txt else default
            except ValueError:
                return default

        def is_fixed(row):
            item = table.item(row, 3)
            return bool(item is not None and item.checkState() == Qt.CheckState.Checked)

        t0 = value(0, 0.0)
        t0_lb = bound_val(0, 1, -np.inf)
        t0_ub = bound_val(0, 2, np.inf)

        irf_val = value(1, 0.2)
        irf_lb = max(1e-4, bound_val(1, 1, 0.01))
        irf_ub = bound_val(1, 2, np.inf)

        if not convolve:
            return t0, None, (t0_lb, t0_ub), (irf_lb, irf_ub), not is_fixed(0), False
        return t0, irf_val, (t0_lb, t0_ub), (irf_lb, irf_ub), not is_fixed(0), not is_fixed(1)

    def fit_method(self) -> str:
        combo = getattr(self, "FitMethod", None)
        return str(combo.currentData() or "trf") if combo is not None else "trf"

    # ------------------------------------------------------------------ #
    #                              Fitting                               #
    # ------------------------------------------------------------------ #
    def run_fit(self, preview: bool = False):
        """Fit the loaded dataset with the model shown in the panel.

        ``preview=True`` evaluates the model at the current parameters without
        optimising, so the guess can be judged before committing to a fit.
        """
        if self.dataset is None:
            return
        try:
            taus, (tau_lbs, tau_ubs), fixed = self.read_lifetimes()
        except ValueError as exc:
            QMessageBox.warning(self, "Check the lifetimes", str(exc))
            return

        t0, irf_fwhm, (t0_lb, t0_ub), (irf_lb, irf_ub), fit_t0, fit_irf = self.read_irf()
        delay_range, probe_range = self.fit_limits()
        model_type = self.model_type()
        use_weights = self.UseNoiseWeightsCheckBox.isChecked()

        # Build full parameter bounds matching model parameter packing
        lo = list(tau_lbs)
        hi = list(tau_ubs)
        if fit_t0:
            lo.append(t0_lb)
            hi.append(t0_ub)
        if fit_irf:
            lo.append(irf_lb)
            hi.append(irf_ub)
        bounds = (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))

        kwargs = dict(
            taus=taus,
            fixed=list(fixed),
            bounds=bounds,
            t0=t0,
            irf_fwhm=irf_fwhm,
            coherent_artifact=self.fit_coherent_artifact(),
            fit_t0=fit_t0 and not preview,
            fit_irf=fit_irf and not preview,
            use_weights=use_weights,
            delay_range=delay_range,
            probe_range=probe_range,
            method=self.fit_method(),
        )

        sc_entries = getattr(self, "_spectral_constraints", None)
        extra_monitor_names: list[str] = []
        if sc_entries:
            from ..spectral_constraints_dialog import entries_to_engine_kwargs

            sp_labels = self._current_species_labels() if hasattr(self, "_current_species_labels") else []
            sc_kw = entries_to_engine_kwargs(
                sc_entries,
                sp_labels,
                share_warp=bool(getattr(self, "_share_probe_warp", False)),
                apply_warp_to_gs=bool(getattr(self, "_apply_warp_to_gs", True)),
            )
            for k_sc in ("fixed_spectra", "zero_windows", "sign_mask"):
                if sc_kw.get(k_sc) is not None:
                    kwargs[k_sc] = sc_kw[k_sc]
            if sc_kw.get("fixed_spectra") and any(
                getattr(spec, "kind", "difference") == "absorption"
                for spec in sc_kw["fixed_spectra"].values()
            ):
                gs_arr = getattr(self.dataset, "gs_spectrum", None)
                if gs_arr is not None:
                    kwargs["ground_state"] = gs_arr
                    mode_combo = getattr(self, "GSBModeComboBox", None)
                    spin = getattr(self, "GSBScaleSpinBox", None)
                    if mode_combo is not None and mode_combo.currentIndex() == 2 and spin is not None:
                        kwargs["gs_scale"] = float(spin.value())
            if sc_kw.get("fixed_spectra") and not preview:
                try:
                    p_tmp = np.asarray(self.dataset.probe, dtype=float)
                    if probe_range is not None:
                        p_lo, p_hi = sorted((float(probe_range[0]), float(probe_range[1])))
                        p_sub = p_tmp[(p_tmp >= p_lo) & (p_tmp <= p_hi)]
                        if p_sub.size >= 2:
                            p_tmp = p_sub
                    rc = pr.fit.resolve_spectral_constraints(
                        species_labels=sp_labels,
                        target_probe=p_tmp,
                        fixed_spectra=sc_kw["fixed_spectra"],
                    )
                    extra_monitor_names = rc.warp_param_names()
                except Exception:
                    extra_monitor_names = []

        self.statusBar().showMessage(
            ("Previewing: " if preview else "Fitting: ") + self.describe_fit_limits()
        )
        progress = None
        if not preview:
            self._open_monitor(taus, fit_t0, fit_irf, fixed, extra_names=extra_monitor_names)
            monitor = getattr(self, "_monitor", None)
            if monitor is not None:
                progress = monitor
            else:
                progress = QProgressDialog("Fitting...", "Cancel", 0, 0, self)
                progress.setWindowTitle("PyRATE-TA")
                progress.setWindowModality(Qt.WindowModality.WindowModal)
                progress.setMinimumDuration(400)
                progress.setAutoClose(True)
                progress.show()
            kwargs["callback"] = self._make_progress_callback(progress)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            scheme = getattr(self, "custom_scheme", None)
            if model_type == str(pr.ModelType.TARGET) and scheme is None:
                QMessageBox.information(
                    self,
                    "No scheme defined",
                    "A target fit needs a kinetic scheme. Press 'Define model...' and "
                    "write one, or choose a template.",
                )
                return
            if model_type == str(pr.ModelType.TARGET):
                kwargs.pop("model_type", None)
                if preview:
                    for key in ("fixed", "bounds", "fit_t0", "fit_irf", "method"):
                        kwargs.pop(key, None)
                    self.fit_result = pr.preview_global(self.dataset, scheme=scheme, **kwargs)
                else:
                    self.fit_result = pr.fit_target(self.dataset, scheme=scheme, **kwargs)
            elif preview:
                # Nothing is optimised: the model is evaluated at the parameters
                # as typed and the spectra follow from them.
                for key in ("fixed", "bounds", "fit_t0", "fit_irf", "method"):
                    kwargs.pop(key, None)
                self.fit_result = pr.preview_global(self.dataset, model_type=model_type, **kwargs)
            else:
                self.fit_result = pr.fit_global(self.dataset, model_type=model_type, **kwargs)
        except _FitCancelled:
            # Must precede the generic handler: cancelling is not a failure.
            self.statusBar().showMessage("Fit cancelled", 4000)
            logger.info("Fit cancelled by the user.")
            return
        except pr.NoiseUnavailableError as exc:
            QMessageBox.warning(self, "No noise available", str(exc))
            return
        except Exception as exc:
            logger.debug("fit failed", exc_info=True)
            QMessageBox.critical(self, "Fit failed", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
            if progress is not None:
                progress.close()
            self._close_monitor()

        self._show_fit_result(preview=preview)
        if pr.get_settings().autosave_session:
            self.save_fit_session(ask=False)

    def _open_monitor(self, taus, fit_t0: bool, fit_irf: bool, fixed, *, extra_names=None):
        """Open the live parameter window, if the settings ask for one.

        The names must match the optimiser's vector, which appends ``t0`` and
        the IRF width *only when they are free* -- the same order
        ``KineticModel.param_names()`` uses, rebuilt here because the model does
        not exist yet when the window opens.
        """
        from ..monitor import make_monitor

        names = [f"tau{i + 1}" for i in range(len(taus))]
        flags = list(fixed)
        if fit_t0:
            names.append("t0")
            flags.append(False)
        if fit_irf:
            names.append("IRF")
            flags.append(False)
        if extra_names:
            for en in extra_names:
                names.append(str(en))
                flags.append(False)
        self._monitor = make_monitor(self, names, fixed=flags)

    def _close_monitor(self):
        """Close the live window, keeping the trajectory it recorded."""
        monitor = getattr(self, "_monitor", None)
        if monitor is None:
            return
        try:
            self._monitor_history = monitor.history()
            monitor.close()
        except Exception:
            logger.debug("could not close the parameter monitor", exc_info=True)
        self._monitor = None

    def _make_progress_callback(self, progress):
        """Adapt the optimiser's callback to the progress dialog.

        Cancelling raises inside the residual function, which is the only way
        to stop ``least_squares`` mid-run; the caller turns that into a plain
        "cancelled" message rather than an error, since the user asked for it.
        """

        def report(n_eval: int, params, cost: float) -> None:
            if progress.wasCanceled():
                raise _FitCancelled
            progress.setLabelText(
                f"Fitting: {n_eval} evaluation(s), cost {cost:.5g}\n"
                + ", ".join(format_lifetime(v) for v in params[: self.RateFitTable.rowCount()])
            )
            monitor = getattr(self, "_monitor", None)
            if monitor is not None:
                # The monitor decides whether this evaluation is due; it also
                # pumps the event loop, so no second processEvents is needed.
                monitor.update_parameters(n_eval, params, cost)
            else:
                QApplication.processEvents()

        return report

    # ------------------------------------------------------------------ #
    #                            Sessions                                #
    # ------------------------------------------------------------------ #
    def save_fit_session(self, ask: bool = True):
        """Write the current fit, with its reproducibility payload, to disk."""
        if self.fit_result is None:
            return
        default = pr.io.default_session_path(self.fit_result, self._get_dialog_dir())
        path = str(default)
        if ask:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save fit session", path, "PyRATE-TA fit session (*.prfit)"
            )
            if not path:
                return
        try:
            written = pr.save_fit(path, self.fit_result)
        except Exception as exc:
            logger.exception("saving the fit session failed")
            QMessageBox.critical(self, "Could not save", str(exc))
            return
        self._last_dir = str(Path(path).parent)
        self.statusBar().showMessage(f"Fit session saved to {written.name}", 6000)

    def load_fit_session(self):
        """Open a saved session and report it.

        The reopened fit is shown and summarised, but it is not made the live
        result: it has no dataset behind it, and pretending otherwise would
        invite a "refit" of something that cannot be refitted.
        """
        start = self._get_dialog_dir()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open fit session",
            start,
            "PyRATE-TA fit session (*.prfit);;All files (*)",
        )
        if not path:
            return
        self._last_dir = str(Path(path).parent)
        try:
            loaded = pr.load_fit(path)
        except Exception as exc:
            logger.debug("loading the fit session failed", exc_info=True)
            QMessageBox.critical(self, "Could not open", str(exc))
            return
        if isinstance(loaded, pr.LoadedJointFit):
            logger.info("%s", loaded.summary())
            self.statusBar().showMessage(f"Opened joint session {loaded!r}", 8000)
            if hasattr(self, "open_joint_fit_dialog"):
                self.open_joint_fit_dialog(loaded_joint_fit=loaded)
            return
        logger.info("%s", loaded.summary())
        QMessageBox.information(self, "Fit session", loaded.summary())
        self.statusBar().showMessage(f"Opened {loaded!r}", 8000)

    def _export_stem(self, fit) -> str:
        """Dataset filename stem used for default CSV and summary filenames."""
        source = getattr(fit, "source", None) or getattr(self, "_current_path", None)
        if source:
            stem = Path(str(source)).stem
            if stem:
                return stem
        return "pyrate_fit"

    def _active_gsb_recovery_for_export(self):
        """Return ``(species_ds, s_abs, bleach_res, want_gsb)`` matching GUI state."""
        fit = getattr(self, "fit_result", None)
        gsb_chk = getattr(self, "GSBRecoveryCheckBox", None)
        want_gsb = bool(gsb_chk is not None and gsb_chk.isChecked())
        if fit is not None and str(getattr(fit, "model_type", "")).lower().startswith("parallel"):
            want_gsb = False
        species_ds = self._species_dataset() if self.dataset is not None else None
        if not want_gsb or self.dataset is None:
            return species_ds, None, None, want_gsb
        resolved = self._resolved_species_spectra_data(recover_gsb=True)
        if resolved is None:
            return species_ds, None, None, want_gsb
        species_ds, s_abs, _, _, _, _, bleach_res, _, _ = resolved
        return species_ds, s_abs, bleach_res, want_gsb

    def export_species_spectra(self, path: str | Path | None = None):
        """Export fitted DAS/EAS/SAS spectra to CSV plus a companion ``.txt`` summary."""
        if isinstance(path, bool):
            path = None
        fit = getattr(self, "fit_result", None)
        if fit is None:
            return None

        ts = getattr(fit, "timestamp", None) or pr.make_timestamp()
        kind = fit.spectra_kind
        stem = self._export_stem(fit)
        start_dir = Path(self._get_dialog_dir())

        if path is None:
            default_path = start_dir / f"{stem}_{kind}_{ts}.csv"
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                f"Export {kind} spectra",
                str(default_path),
                "CSV files (*.csv);;Tab-separated files (*.tsv);;All files (*)",
            )
            if not chosen:
                return None
            target = Path(chosen)
        else:
            target = Path(path)

        species_ds, s_abs, bleach_res, want_gsb = self._active_gsb_recovery_for_export()
        ds_ref = species_ds if species_ds is not None else self.dataset

        try:
            written = pr.export_spectra(
                fit,
                target,
                dataset=ds_ref,
                recover_gsb=want_gsb and (s_abs is None),
                S_abs=s_abs,
                bleach_result=bleach_res,
                timestamp=ts,
            )
            suffix_tag = f"_{kind}_{ts}"
            base_stem = (
                written.stem[: -len(suffix_tag)]
                if written.stem.endswith(suffix_tag) and len(written.stem) > len(suffix_tag)
                else (stem if written.stem == f"{stem}_{kind}_{ts}" else written.stem)
            )
            summary_path = pr.export_fit_summary(
                fit,
                written.parent / f"{base_stem}_fit_summary_{ts}.txt",
                dataset=ds_ref,
                timestamp=ts,
                bleach_result=bleach_res,
            )
        except Exception as exc:
            logger.debug("exporting %s spectra failed", kind, exc_info=True)
            QMessageBox.warning(self, f"Export {kind} failed", str(exc))
            return None

        self._last_dir = str(written.parent)
        self.statusBar().showMessage(
            f"Exported {written.name} and {summary_path.name}", 6000
        )
        return written

    def export_concentrations(self, path: str | Path | None = None):
        """Export fitted concentration profiles ``C(t)`` to CSV plus a ``.txt`` summary."""
        if isinstance(path, bool):
            path = None
        fit = getattr(self, "fit_result", None)
        if fit is None:
            return None

        ts = getattr(fit, "timestamp", None) or pr.make_timestamp()
        stem = self._export_stem(fit)
        start_dir = Path(self._get_dialog_dir())

        if path is None:
            default_path = start_dir / f"{stem}_concentrations_{ts}.csv"
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "Export concentration profiles C(t)",
                str(default_path),
                "CSV files (*.csv);;Tab-separated files (*.tsv);;All files (*)",
            )
            if not chosen:
                return None
            target = Path(chosen)
        else:
            target = Path(path)

        species_ds, _, bleach_res, _ = self._active_gsb_recovery_for_export()
        ds_ref = species_ds if species_ds is not None else self.dataset

        try:
            written = pr.export_concentrations(
                fit,
                target,
                dataset=ds_ref,
                timestamp=ts,
            )
            suffix_tag = f"_concentrations_{ts}"
            base_stem = (
                written.stem[: -len(suffix_tag)]
                if written.stem.endswith(suffix_tag) and len(written.stem) > len(suffix_tag)
                else (stem if written.stem == f"{stem}_concentrations_{ts}" else written.stem)
            )
            summary_path = pr.export_fit_summary(
                fit,
                written.parent / f"{base_stem}_fit_summary_{ts}.txt",
                dataset=ds_ref,
                timestamp=ts,
                bleach_result=bleach_res,
            )
        except Exception as exc:
            logger.debug("exporting concentration profiles failed", exc_info=True)
            QMessageBox.warning(self, "Export concentrations failed", str(exc))
            return None

        self._last_dir = str(written.parent)
        self.statusBar().showMessage(
            f"Exported {written.name} and {summary_path.name}", 6000
        )
        return written

    def export_surfaces(
        self,
        target: str | Path | None = None,
        *,
        surface_format: str = "csv",
        as_zip: bool = False,
    ):
        """Export Data, Fit, and Residual 2D surfaces + ``.txt`` summary at once."""
        if isinstance(target, bool):
            target = None
        fit = getattr(self, "fit_result", None)
        if fit is None:
            return None

        ts = getattr(fit, "timestamp", None) or pr.make_timestamp()
        stem = self._export_stem(fit)
        start_dir = Path(self._get_dialog_dir())
        stem_override: str | None = None
        want_zip = bool(as_zip)
        fmt = surface_format.strip().lstrip(".").lower() or "csv"

        if target is None:
            filters = (
                "CSV surfaces (*.csv);;"
                "PyMORGAN PDAT surfaces (*.pdat);;"
                "Tab-separated surfaces (*.tsv);;"
                "Single ZIP archive - CSV surfaces (*.zip);;"
                "Single ZIP archive - PDAT surfaces (*.zip)"
            )
            init_filter = (
                "Single ZIP archive - CSV surfaces (*.zip)"
                if want_zip
                else ("PyMORGAN PDAT surfaces (*.pdat)" if fmt == "pdat" else "CSV surfaces (*.csv)")
            )
            default_ext = "zip" if want_zip else fmt
            default_path = start_dir / f"{stem}_surfaces_{ts}.{default_ext}"
            chosen, selected_filter = QFileDialog.getSaveFileName(
                self,
                "Export Data, Fit & Residual Surfaces",
                str(default_path),
                filters,
                init_filter,
            )
            if not chosen:
                return None
            chosen_path = Path(chosen)
            sfx = chosen_path.suffix.lower()
            if sfx == ".pdat" or "PDAT" in selected_filter:
                fmt = "pdat"
            elif sfx == ".tsv" or "Tab-separated" in selected_filter:
                fmt = "tsv"
            else:
                fmt = "csv"
            want_zip = sfx == ".zip" or "ZIP" in selected_filter
            raw_stem = chosen_path.stem
            for suffix_tag in (f"_surfaces_{ts}", f"_{ts}", "_surfaces"):
                if raw_stem.endswith(suffix_tag) and len(raw_stem) > len(suffix_tag):
                    raw_stem = raw_stem[: -len(suffix_tag)]
                    break
            if raw_stem:
                stem_override = raw_stem
            dest = chosen_path if want_zip else chosen_path.parent
        else:
            tp = Path(target)
            sfx = tp.suffix.lower()
            if sfx == ".zip":
                want_zip = True
                dest = tp
            elif sfx in {".pdat", ".tsv", ".csv"}:
                fmt = sfx.lstrip(".")
                raw_stem = tp.stem
                for suffix_tag in (f"_surfaces_{ts}", f"_{ts}", "_surfaces"):
                    if raw_stem.endswith(suffix_tag) and len(raw_stem) > len(suffix_tag):
                        raw_stem = raw_stem[: -len(suffix_tag)]
                        break
                stem_override = raw_stem or stem
                dest = tp.parent
            else:
                dest = tp
                if stem_override is None:
                    stem_override = stem

        species_ds, _, bleach_res, _ = self._active_gsb_recovery_for_export()
        ds_ref = species_ds if species_ds is not None else self.dataset

        try:
            paths = pr.export_surfaces(
                fit,
                dest,
                dataset=ds_ref,
                surface_format=fmt,
                as_zip=want_zip,
                stem_override=stem_override,
                timestamp=ts,
                bleach_result=bleach_res,
            )
        except Exception as exc:
            logger.debug("exporting 2D surfaces failed", exc_info=True)
            QMessageBox.warning(self, "Export surfaces failed", str(exc))
            return None

        if paths.archive is not None:
            self._last_dir = str(paths.archive.parent)
            self.statusBar().showMessage(
                f"Exported surfaces bundle to {paths.archive.name}", 6000
            )
        else:
            self._last_dir = str(paths.data.parent)
            self.statusBar().showMessage(
                f"Exported {paths.data.name}, {paths.fit.name}, {paths.residuals.name}, and {paths.summary.name}",
                6000,
            )
        return paths

    def export_all_fit_results(
        self,
        directory: str | Path | None = None,
        *,
        surface_format: str = "csv",
        as_zip: bool = False,
    ):
        """Export DAS/EAS/SAS, concentrations, 2D surfaces, and ``.txt`` summary (folder or ``.zip``)."""
        if isinstance(directory, bool):
            directory = None
        fit = getattr(self, "fit_result", None)
        if fit is None:
            return None

        ts = getattr(fit, "timestamp", None) or pr.make_timestamp()
        stem = self._export_stem(fit)
        start_dir = Path(self._get_dialog_dir())
        stem_override: str | None = None
        want_zip = bool(as_zip)
        fmt = surface_format.strip().lstrip(".").lower() or "csv"

        if directory is None:
            filters = (
                "Folder bundle - CSV surfaces (*.csv);;"
                "Folder bundle - PDAT surfaces (*.pdat);;"
                "Single ZIP archive - CSV surfaces (*.zip);;"
                "Single ZIP archive - PDAT surfaces (*.zip)"
            )
            init_filter = (
                (
                    "Single ZIP archive - PDAT surfaces (*.zip)"
                    if fmt == "pdat"
                    else "Single ZIP archive - CSV surfaces (*.zip)"
                )
                if want_zip
                else (
                    "Folder bundle - PDAT surfaces (*.pdat)"
                    if fmt == "pdat"
                    else "Folder bundle - CSV surfaces (*.csv)"
                )
            )
            default_ext = "zip" if want_zip else fmt
            default_path = start_dir / f"{stem}_fit_results_{ts}.{default_ext}"
            chosen, selected_filter = QFileDialog.getSaveFileName(
                self,
                "Export All Fit Results (Spectra, Concentrations, Surfaces & Summary)",
                str(default_path),
                filters,
                init_filter,
            )
            if not chosen:
                return None
            chosen_path = Path(chosen)
            sfx = chosen_path.suffix.lower()
            if sfx == ".pdat" or "PDAT" in selected_filter:
                fmt = "pdat"
            elif sfx == ".tsv":
                fmt = "tsv"
            else:
                fmt = "csv"
            want_zip = sfx == ".zip" or "ZIP" in selected_filter
            raw_stem = chosen_path.stem
            for suffix_tag in (f"_fit_results_{ts}", f"_{ts}", "_fit_results"):
                if raw_stem.endswith(suffix_tag) and len(raw_stem) > len(suffix_tag):
                    raw_stem = raw_stem[: -len(suffix_tag)]
                    break
            if raw_stem:
                stem_override = raw_stem
            dest = chosen_path if want_zip else chosen_path.parent
        else:
            tp = Path(directory)
            sfx = tp.suffix.lower()
            if sfx == ".zip":
                want_zip = True
                dest = tp
            elif sfx in {".pdat", ".tsv", ".csv"}:
                fmt = sfx.lstrip(".")
                raw_stem = tp.stem
                for suffix_tag in (f"_fit_results_{ts}", f"_{ts}", "_fit_results"):
                    if raw_stem.endswith(suffix_tag) and len(raw_stem) > len(suffix_tag):
                        raw_stem = raw_stem[: -len(suffix_tag)]
                        break
                stem_override = raw_stem or stem
                dest = tp.parent
            else:
                dest = tp
                if stem_override is None:
                    stem_override = stem

        species_ds, s_abs, bleach_res, want_gsb = self._active_gsb_recovery_for_export()
        ds_ref = species_ds if species_ds is not None else self.dataset

        try:
            paths = pr.export_fit_results(
                fit,
                dest,
                dataset=ds_ref,
                recover_gsb=want_gsb and (s_abs is None),
                S_abs=s_abs,
                bleach_result=bleach_res,
                include_surfaces=True,
                surface_format=fmt,
                as_zip=want_zip,
                stem_override=stem_override,
                timestamp=ts,
            )
        except Exception as exc:
            logger.debug("exporting all fit results failed", exc_info=True)
            QMessageBox.warning(self, "Export fit results failed", str(exc))
            return None

        if paths.archive is not None:
            self._last_dir = str(paths.archive.parent)
            self.statusBar().showMessage(
                f"Exported complete fit bundle to {paths.archive.name}", 6000
            )
        else:
            self._last_dir = str(paths.spectra.parent)
            self.statusBar().showMessage(
                f"Exported {paths.spectra.name}, {paths.concentrations.name}, "
                f"3 surfaces ({fmt.upper()}), and {paths.summary.name}",
                6000,
            )
        return paths

    def _show_fit_result(self, preview: bool = False):
        """Fill the read-outs, enable the views, and draw the outcome."""
        fit = self.fit_result
        if fit is None:
            return

        self.Chi2Value.setText(f"{fit.statistic.value:.5g}")
        self._update_statistic_label()
        for name in _FIT_ONLY_WIDGETS:
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(True)
                widget.setToolTip(_TOOLTIPS.get(name, ""))
        self._update_species_button()
        if hasattr(self, "_sync_gsb_controls"):
            self._sync_gsb_controls(str(fit.model_type))

        self._write_fitted_lifetimes(fit)
        if getattr(self, "_render_timer", None) is not None and self._render_timer.isActive():
            self._render_timer.stop()
        # The panels now have a fit to overlay: data as points, model as lines.
        self.render_all()
        self.statusBar().showMessage(
            ("Preview" if preview else "Fit")
            + f": {', '.join(format_lifetime(v) for v in fit.taus)}"
            + f" | {fit.statistic}",
        )
        self._render_species_spectra()
        self._autoplot_after_fit(preview=preview)
        if fit.report is not None and not fit.converged:
            QMessageBox.warning(
                self,
                "Fit did not converge",
                f"{fit.report}\n\nThe values shown are the last trial parameters, not a result.",
            )
        if pr.get_settings().open_scheme_after_fit:
            self._popout_scheme()
        if hasattr(self, "_sync_script_export_actions"):
            self._sync_script_export_actions()

    def _update_species_button(self):
        """Name the spectra button after the model's own spectra.

        A parallel fit gives DAS, a sequential one EAS and a target one SAS.
        The distinction is not cosmetic -- it is what the spectra may be
        interpreted as -- so the button says which one it will open, taking the
        model from the result when there is one and from the selection
        otherwise.
        """
        button = getattr(self, "PlotSpeciesSpectraButton", None)
        exp_btn = getattr(self, "ExportSpeciesButton", None)
        exp_act = getattr(self, "actionExportSpectra", None)
        if button is None and exp_btn is None and exp_act is None:
            return
        fit = getattr(self, "fit_result", None)
        if fit is not None:
            kind = fit.spectra_kind
        else:
            kind = {
                str(pr.ModelType.PARALLEL): "DAS",
                str(pr.ModelType.SEQUENTIAL): "EAS",
                str(pr.ModelType.TARGET): "SAS",
            }.get(self.model_type(), "spectra")
        if button is not None:
            button.setText(f"Plot {kind}")
        exp_btn = getattr(self, "ExportSpeciesButton", None)
        if exp_btn is not None:
            exp_btn.setText(f"Export {kind}...")
        exp_act = getattr(self, "actionExportSpectra", None)
        if exp_act is not None:
            exp_act.setText(f"&Export {kind} (CSV)...")

    @staticmethod
    def _quoting_kwargs() -> dict:
        """How lifetimes are quoted in a legend, from the PyRATE-TA settings.

        ``plot_species_spectra`` builds its own labels, so the policy has to be
        handed to it per call -- PyMORGAN cannot read PyRATE-TA's settings.
        """
        s = pr.get_settings()
        return {
            "printErrors": bool(s.show_uncertainties),
            "pair_round": bool(s.round_uncertainties),
        }

    def _species_dataset(self):
        """The dataset to draw the species spectra against.

        Not necessarily the loaded one: a fit restricted to part of the
        spectral range has spectra on that window only, so the probe axis has
        to be the fit's, not the dataset's.
        """
        from ...plot.matrix import as_fit_dataset

        return as_fit_dataset(self.fit_result, self.dataset)

    def _resolved_species_spectra_data(self, recover_gsb: bool | None = None):
        """Resolve species dataset, component spectra (pure positive if GSB/SE enabled), and reference info.

        Returns
        -------
        tuple: (species_ds, S_plot, Taus, TauErr, isFixTau, modelType, bleach_res, gs_spec, em_spec)
        """
        fit = getattr(self, "fit_result", None)
        if fit is None or self.dataset is None:
            return None

        species_ds = self._species_dataset()
        fit_probe = np.asarray(species_ds.probe, dtype=float)
        Np_fit = len(fit_probe)

        S_fit, Taus, TauErr, isFixTau, modelType = fit.as_species_args()
        S_raw = np.asarray(S_fit, dtype=float)

        if recover_gsb is None:
            gsb_chk = getattr(self, "GSBRecoveryCheckBox", None)
            recover_gsb = gsb_chk.isChecked() if gsb_chk is not None else False

        if not recover_gsb or str(modelType).strip().lower().startswith("parallel"):
            return species_ds, S_raw, Taus, TauErr, isFixTau, modelType, None, None, None

        full_probe = np.asarray(self.dataset.probe, dtype=float)
        probe_order = np.argsort(full_probe)

        def _interp_to_fit(arr_full):
            arr = np.asarray(arr_full, dtype=float).ravel()
            if len(arr) == Np_fit and np.allclose(full_probe, fit_probe):
                return arr
            return np.interp(
                fit_probe, full_probe[probe_order], arr[probe_order], left=0.0, right=0.0
            )

        gs_spec = None
        if getattr(self.dataset, "gs_spectrum", None) is not None:
            gs_spec = _interp_to_fit(self.dataset.gs_spectrum)

        em_spec = None
        if getattr(self.dataset, "em_spectrum", None) is not None:
            em_spec = _interp_to_fit(self.dataset.em_spectrum)

        # Fallback to early-time negative transient signal if no reference spectra were loaded
        if (gs_spec is None or not np.any(gs_spec > 0)) and (em_spec is None or not np.any(em_spec > 0)):
            Z_mat = np.asarray(self.dataset.Z)[:, :, 0] if np.ndim(self.dataset.Z) == 3 else np.asarray(self.dataset.Z)
            t_arr = np.asarray(self.dataset.delays, dtype=float)
            t_pos = t_arr > 0
            early_D_full = Z_mat[t_pos, :][0, :] if np.sum(t_pos) > 0 else Z_mat[0, :]
            early_D = _interp_to_fit(early_D_full)
            est_gs = np.maximum(0.0, -early_D)
            if np.any(est_gs > 0):
                gs_spec = est_gs

        units = getattr(species_ds, "units", None) or {}
        probe_unit = units.get("unitsL_ltx") if isinstance(units, dict) else None
        if not probe_unit:
            probe_unit = (getattr(fit, "settings", None) or {}).get("probe_unit")

        mode_combo = getattr(self, "GSBModeComboBox", None)
        mode_idx = int(mode_combo.currentIndex()) if mode_combo is not None else 0
        if mode_idx == 2:
            spin = getattr(self, "GSBScaleSpinBox", None)
            gs_scale_arg: float | str = float(spin.value()) if spin is not None else "auto"
            method_arg = "positivity"
        elif mode_idx == 1:
            gs_scale_arg = "auto"
            method_arg = "smoothness"
        else:
            gs_scale_arg = "auto"
            method_arg = "positivity"

        se_chk = getattr(self, "GSBSEConvertCheckBox", None)
        apply_se = bool(se_chk.isChecked()) if se_chk is not None else True
        clip_chk = getattr(self, "GSBClipNegativeCheckBox", None)
        clip_neg = bool(clip_chk.isChecked()) if clip_chk is not None else False

        from ...fit.groundstate import compute_absolute_spectra

        bleach_res = compute_absolute_spectra(
            S_raw,
            gs_spectrum=gs_spec,
            gs_scale=gs_scale_arg,
            em_spectrum=em_spec,
            em_scale="auto",
            probe=fit_probe,
            probe_unit=probe_unit,
            apply_se_correction=apply_se,
            method=method_arg,
            clip_negative=clip_neg,
            model_type=str(modelType),
        )
        S_to_plot = bleach_res.S_abs
        self._sync_gsb_readouts(bleach_res, manual_mode=(mode_idx == 2))

        return species_ds, S_to_plot, Taus, TauErr, isFixTau, modelType, bleach_res, gs_spec, em_spec

    def _sync_gsb_readouts(self, bleach_res, *, manual_mode: bool = False) -> None:
        """Update GSB spinbox, slider, and info label without triggering re-renders."""
        gs_val = (
            float(np.max(bleach_res.gs_scale))
            if np.ndim(bleach_res.gs_scale) > 0
            else float(bleach_res.gs_scale)
        )
        spin = getattr(self, "GSBScaleSpinBox", None)
        if spin is not None and not manual_mode:
            spin.blockSignals(True)
            spin.setValue(gs_val)
            spin.blockSignals(False)

        slider = getattr(self, "GSBScaleSlider", None)
        slider_max = max(3.0 * max(float(bleach_res.a_min), 0.05), gs_val * 1.25, 1.0)
        self._gsb_slider_max = slider_max
        if slider is not None and not manual_mode:
            pos = int(round((gs_val / slider_max) * max(slider.maximum(), 1)))
            slider.blockSignals(True)
            slider.setValue(max(0, min(slider.maximum(), pos)))
            slider.blockSignals(False)

        info = getattr(self, "GSBInfoLabel", None)
        if info is not None:
            txt = f"α = {gs_val:.4g} (min {bleach_res.a_min:.4g})"
            if bleach_res.has_em and bleach_res.em_scale is not None:
                em_arr = np.atleast_1d(np.asarray(bleach_res.em_scale, dtype=float))
                txt += " | β = [" + ", ".join(f"{v:.3g}" for v in em_arr) + "]"
            info.setText(txt)

    def _resolved_ss_overlays(self, species_ds, bleach_res=None, gs_spec=None, em_spec=None):
        """Return ``(abs_overlay, em_overlay)`` dicts when steady-state plotting is enabled."""
        plot_ss = bool(
            getattr(self, "plot_ss_spectra", getattr(self, "include_ss_spectra", False))
        )
        if not plot_ss:
            return None, None
        abs_overlay = getattr(self, "ss_abs", None)
        em_overlay = getattr(self, "ss_em", None)
        if bleach_res is not None:
            probe = np.asarray(species_ds.probe, dtype=float)
            dense = getattr(self, "_dense_overlay_dict", None)
            if abs_overlay is None and gs_spec is not None and np.any(gs_spec > 0):
                abs_overlay = (
                    dense(probe, gs_spec)
                    if callable(dense)
                    else {"X": probe, "Y": np.asarray(gs_spec, dtype=float)}
                )
            if em_overlay is None and em_spec is not None and np.any(em_spec > 0):
                em_overlay = (
                    dense(probe, em_spec)
                    if callable(dense)
                    else {"X": probe, "Y": np.asarray(em_spec, dtype=float)}
                )
        return abs_overlay, em_overlay

    @staticmethod
    def _align_ss_overlay_axes(ax) -> None:
        """Ensure the negative steady-state shaded area and its legend are clearly visible."""
        if ax is None or ax.figure is None:
            return
        twins = [
            s for s in ax.figure.axes if s is not ax and getattr(s, "_sharex", None) is ax
        ]
        if not twins:
            return
        ax3 = twins[-1]
        if ax.get_axes_locator() is not None:
            ax3.set_axes_locator(ax.get_axes_locator())
        ax3.set_position(ax.get_position())
        yl = ax.get_ylim()
        if yl[1] > 0 and yl[0] > -0.35 * yl[1]:
            import mpl_axes_aligner

            new_y0 = -0.35 * yl[1]
            ax.set_ylim(new_y0, yl[1])
            ax3.set_ylim(-1.05, 0.05)
            c_pos = (0.0 - new_y0) / (yl[1] - new_y0)
            mpl_axes_aligner.shift.yaxis(ax3, 0, c_pos, expand=True)

        leg1 = ax.get_legend()
        leg3 = ax3.get_legend()
        if leg1 is not None and leg3 is not None:
            try:
                ax.figure.canvas.draw()
                renderer = ax.figure.canvas.get_renderer()
                b1 = leg1.get_window_extent(renderer)
                b3 = leg3.get_window_extent(renderer)
                if b1.overlaps(b3):
                    leg3 = ax3.legend(loc="lower right", handlelength=0.75)
                    if leg3 is not None:
                        leg3.set_draggable(True)
            except Exception:
                pass

    def _popout_species_spectra(self):
        """Open the fitted species spectra in their own window."""
        fit = getattr(self, "fit_result", None)
        if fit is None or self.dataset is None:
            return
        import matplotlib.pyplot as plt
        import pymorgan as pm

        pm.apply_style()
        do_smooth = self._smooth_value() if hasattr(self, "_smooth_value") else 0
        norm = self._norm() if hasattr(self, "_norm") else False

        data_tuple = self._resolved_species_spectra_data()
        if data_tuple is None:
            return
        species_ds, S_to_plot, Taus, TauErr, isFixTau, modelType, bleach_res, gs_spec, em_spec = data_tuple

        abs_overlay, em_overlay = self._resolved_ss_overlays(
            species_ds, bleach_res, gs_spec, em_spec
        )

        try:
            ax = species_ds.plot_species_spectra(
                S_to_plot,
                Taus,
                TauErr,
                isFixTau,
                modelType,
                doSmooth=do_smooth,
                normY=norm,
                species_labels=fit.species_labels() if hasattr(fit, "species_labels") else None,
                Abs=abs_overlay,
                Em=em_overlay,
                **self._quoting_kwargs(),
            )
            self._align_ss_overlay_axes(ax)

        except Exception as exc:
            logger.debug("species-spectra window failed", exc_info=True)
            QMessageBox.warning(self, f"Plot {fit.spectra_kind}", str(exc))
            return
        plt.show(block=False)

    def _popout_concentrations(self):
        """Open the concentration profiles C(t) of the fitted model."""
        fit = getattr(self, "fit_result", None)
        if fit is None:
            return
        import matplotlib.pyplot as plt

        try:
            pr.plot_concentrations(fit)
        except Exception as exc:
            logger.debug("concentration-profile window failed", exc_info=True)
            QMessageBox.warning(self, "Concentration profiles", str(exc))
            return
        plt.show(block=False)

    def _autoplot_after_fit(self, preview: bool = False):
        """Open the post-fit figures the settings ask for.

        Only after a real fit: a preview is a look at a guess, and spawning two
        windows on every click of it would be a nuisance. Each figure has its
        own switch in ``settings.toml``, so this can be turned off without
        losing the buttons.
        """
        if preview:
            return
        s = pr.get_settings()
        if s.plot_species_after_fit:
            self._popout_species_spectra()
        if s.plot_profiles_after_fit:
            self._popout_concentrations()
        chk = getattr(self, "ExtraPlotsAfterFit_CheckBox", None)
        trio_ticked = chk.isChecked() if chk is not None else getattr(s, "plot_trio_after_fit", True)
        if trio_ticked:
            self._popout_data_fit_residuals()

    def _popout_data_fit_residuals(self):
        """Open the 3-column side-by-side Data+Fit+Residuals contour plot in its own window."""
        fit = getattr(self, "fit_result", None)
        if fit is None or self.dataset is None:
            return
        import matplotlib.pyplot as plt
        import pymorgan as pm

        from ...plot.matrix import plot_data_fit_residuals

        pm.apply_style()
        pc = getattr(self, "plot_controls", None)
        kwargs = pc.contour_kwargs() if pc is not None else {}
        try:
            plot_data_fit_residuals(fit, self.dataset, **kwargs)
        except Exception as exc:
            logger.debug("Data+Fit+Residuals plot failed", exc_info=True)
            QMessageBox.warning(self, "Plot failed", str(exc))
            return
        plt.show(block=False)


    def _write_fitted_lifetimes(self, fit):
        """Put the fitted lifetimes, t0 and IRF width (delta) back in the initial guess tables."""
        decimals = int(pr.get_settings().table_decimals)

        # 1. Lifetime table (RateFitTable)
        table = self.RateFitTable
        for row, (tau, err) in enumerate(zip(fit.taus, fit.tau_err, strict=False)):
            if row >= table.rowCount():
                break
            item = QTableWidgetItem(format_lifetime(tau, f"%.{decimals}g"))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if np.isfinite(err):
                item.setToolTip(f"1-sigma uncertainty: {err:.3g}")
            table.setItem(row, 0, item)

        # 2. IRF table (IRFtable: Row 0 = t0, Row 1 = delta / irf_fwhm)
        irf_table = getattr(self, "IRFtable", None)
        if irf_table is not None and irf_table.rowCount() >= 2:
            t0 = getattr(fit, "t0", None)
            t0_err = getattr(fit, "t0_err", None)
            if t0 is not None and np.isfinite(t0):
                t0_item = QTableWidgetItem(f"{t0:.{decimals}g}")
                t0_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if t0_err is not None and np.isfinite(t0_err):
                    t0_item.setToolTip(f"1-sigma uncertainty: {t0_err:.3g}")
                irf_table.setItem(0, 0, t0_item)

            irf_fwhm = getattr(fit, "irf_fwhm", None)
            irf_err = getattr(fit, "irf_err", None)
            if irf_fwhm is not None and np.isfinite(irf_fwhm):
                irf_item = QTableWidgetItem(f"{irf_fwhm:.{decimals}g}")
                irf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if irf_err is not None and np.isfinite(irf_err):
                    irf_item.setToolTip(f"1-sigma uncertainty: {irf_err:.3g}")
                irf_table.setItem(1, 0, irf_item)


    def _copy_lifetimes(self):
        """Copy the fitted lifetimes (with uncertainties) to the clipboard."""
        if self.fit_result is None:
            return
        rows = [
            f"{format_lifetime(tau)}\t{err:.4g}"
            if np.isfinite(err)
            else f"{format_lifetime(tau)}\t"
            for tau, err in zip(self.fit_result.taus, self.fit_result.tau_err, strict=True)
        ]
        QApplication.clipboard().setText("\n".join(rows))
        self.statusBar().showMessage("Lifetimes copied to the clipboard", 3000)

    def _reset_fit(self):
        """Discard the fit and return to the data view."""
        self.fit_result = None
        self.Chi2Value.clear()
        self.ShowDataButton.setChecked(True)
        for name in _FIT_ONLY_WIDGETS:
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(False)
                widget.setToolTip("No fit result yet")
        self._update_species_button()
        if hasattr(self, "_sync_gsb_controls"):
            self._sync_gsb_controls(self.model_type() if hasattr(self, "model_type") else None)
        if hasattr(self, "_reset_tables"):
            self._reset_tables()
        self.render_all()
        if hasattr(self, "_sync_script_export_actions"):
            self._sync_script_export_actions()
        self.statusBar().showMessage("Fit discarded and parameters reset", 3000)


    # ------------------------------------------------------------------ #
    #                            Displaying                              #
    # ------------------------------------------------------------------ #
    def current_view(self) -> str:
        if self.is_lda_tab_active():
            if getattr(self, "lda_result", None) is None:
                return "data"
            res_btn = getattr(self, "LDAShowResidualsButton", None)
            if res_btn is not None and res_btn.isChecked():
                return "residuals"
            fit_btn = getattr(self, "LDAShowFitButton", None)
            if fit_btn is not None and fit_btn.isChecked():
                return "fit"
            return "data"
        if getattr(self, "fit_result", None) is None:
            return "data"
        if getattr(self, "ShowResidualsButton", None) is not None and (
            self.ShowResidualsButton.isChecked()
        ):
            return "residuals"
        if getattr(self, "ShowFitButton", None) is not None and self.ShowFitButton.isChecked():
            return "fit"
        return "data"

    def _on_view_changed(self):
        """Redraw the panels for the selected view (data / fit / residuals)."""
        if self.dataset is None:
            return
        self.render_all()
        if not self.is_lda_tab_active() and getattr(self, "fit_result", None) is not None:
            self._render_species_spectra()

    def _on_fitting_tab_changed(self, *_args):
        """Sync Explorer overlays, limit status and species spectra when switching tabs."""
        if hasattr(self, "_sync_script_export_actions"):
            self._sync_script_export_actions()
        if self.dataset is None:
            return
        if hasattr(self, "statusBar") and self.statusBar():
            self.statusBar().showMessage(self.describe_fit_limits(), 4000)
        self.render_all()
        if not self.is_lda_tab_active() and getattr(self, "fit_result", None) is not None:
            self._render_species_spectra()

    def _render_species_spectra(self):
        """Replace the spectra panel with the fitted species spectra.

        Drawn by PyMORGAN's own ``plot_species_spectra``, consuming pure positive
        component spectra when GSB / SE recovery is active.
        """
        fit = self.fit_result
        if fit is None or self.dataset is None:
            return
        data_tuple = self._resolved_species_spectra_data()
        if data_tuple is None:
            return
        species_ds, S_to_plot, Taus, TauErr, isFixTau, modelType, bleach_res, gs_spec, em_spec = data_tuple

        ax = self.axis("spectra")
        if ax is not None and ax.figure is not None:
            for sibling in list(ax.figure.axes):
                if sibling is not ax and getattr(sibling, "_sharex", None) is ax:
                    sibling.remove()
        ax.clear()
        abs_overlay, em_overlay = self._resolved_ss_overlays(
            species_ds, bleach_res, gs_spec, em_spec
        )
        try:
            species_ds.plot_species_spectra(
                S_to_plot,
                Taus,
                TauErr,
                isFixTau,
                modelType,
                ax=ax,
                fig=self.PlotArea.figure,
                settings=self.embedded_settings(),
                species_labels=fit.species_labels() if hasattr(fit, "species_labels") else None,
                Abs=abs_overlay,
                Em=em_overlay,
                **self._quoting_kwargs(),
            )
            self._align_ss_overlay_axes(ax)
        except Exception:
            logger.debug("species-spectra preview failed", exc_info=True)
            return
        self._style_preview(self.PlotArea)
        self.PlotArea.canvas.draw_idle()

    def edit_scheme(self):
        """Open the K-matrix editor and adopt the scheme it returns."""
        try:
            from ..scheme_dialog import edit_scheme

            previous = getattr(self, "custom_scheme", None)
            scheme = edit_scheme(self, text=previous.source_text if previous else None)
            if scheme is None:
                return
            self.custom_scheme = scheme
            self.TargetButton.setChecked(True)
            # The rate table must match the scheme: one row per rate constant, named.
            self._set_component_count(scheme.n_rates)
            self.RateFitTable.setVerticalHeaderLabels(list(scheme.parameter_names()))
            if hasattr(self, "_sync_spectral_constraints"):
                self._sync_spectral_constraints()
            self.statusBar().showMessage(f"Scheme: {scheme.label}", 8000)
            logger.info("Target scheme set: %s", scheme.label)
        except Exception as exc:
            logger.exception("Target scheme editor failed: %s", exc)
            QMessageBox.critical(self, "Scheme Error", f"Could not update kinetic scheme:\n{exc}")

    def scheme_source(self):
        """``(object, taus)`` describing the model as it stands right now.

        Resolved rather than guessed, in this order:

        1. a scheme written in the editor, with the lifetimes from the table;
        2. otherwise the selected family, built for as many components as the
           table has rows.

        A target family with no scheme yet is refused with an instruction, not a
        traceback: there is nothing to compile until a scheme exists.
        """
        lt_res = self.read_lifetimes()
        taus = lt_res[0]
        scheme = getattr(self, "custom_scheme", None)
        if scheme is not None:
            needed = int(scheme.n_rates)
            if len(taus) < needed:
                raise ValueError(
                    f"the scheme has {needed} rate constant(s) but the table has "
                    f"{len(taus)} row(s); add rows, or reopen 'Define model...'"
                )
            return scheme, taus[:needed]

        if self.model_type() == str(pr.ModelType.TARGET):
            raise ValueError(
                "a target model has no scheme yet: press 'Define model...' and write one "
                "(or pick a template) before drawing it"
            )
        return pr.make_model(self.model_type(), len(taus)), taus

    def _popout_scheme(self):
        """Open the kinetic-scheme diagram of the current model in its own window."""
        if self.dataset is None:
            return
        import matplotlib.pyplot as plt

        try:
            obj, taus = self.scheme_source()
            pr.plot_scheme(obj, taus=taus)
        except ValueError as exc:
            # A model that cannot be drawn yet is a state, not a failure.
            logger.debug("no drawable scheme", exc_info=True)
            QMessageBox.information(self, "Kinetic scheme", str(exc))
            return
        except Exception as exc:
            logger.debug("scheme diagram failed", exc_info=True)
            QMessageBox.warning(self, "Scheme diagram", str(exc))
            return
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plt.tight_layout()
        except Exception:
            pass
        plt.show(block=False)

