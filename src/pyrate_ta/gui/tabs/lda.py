"""GUI mixin for Lifetime Density Analysis (LDA) tab."""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyqt6")

import numpy as np
import pymorgan as pm
from PyQt6.QtWidgets import QMessageBox

from pyrate_ta.fit.lda import solve_lda
from pyrate_ta.log import get_logger
from pyrate_ta.plot.lda import plot_evidence, plot_l_curve, plot_lda_map, plot_lda_offset

logger = get_logger(__name__)

_MAXENT_ALPHA_ITEMS = (
    "\u03c7\u00b2 = N (discrepancy)",
    "Bayesian (Bryan)",
    "L-Curve Corner",
    "GCV Minimum",
    "Manual (fixed \u03bb)",
)


def _alpha_method_from_text(txt: str, maxent: bool) -> str:
    """Map the text of the strength-method combo to a ``solve_lda`` ``alpha_method``."""
    txt = txt.lower()
    if "manual" in txt or "fixed" in txt:
        return "manual"
    if "bayes" in txt:
        return "bayes"
    if "gcv" in txt:
        return "gcv"
    if "morozov" in txt or "\u03c7" in txt or "discrepancy" in txt:
        return "chi2" if maxent else "morozov"
    return "lcurve"


class LDATabMixin:
    """GUI mixin for running and visualising LDA in the 2nd tab."""

    def _init_lda_tab_from_settings(self) -> None:
        """Pre-populate the LDA tab widgets from the active Settings.

        The ``[lda]`` block in ``settings.toml`` is the CLI/script mechanism
        for setting LDA defaults.  The GUI tab reads those defaults here once
        at start-up, so a user who edits the file sees the change reflected in
        the widgets the next time the window opens.  From that point the widgets
        are the canonical control surface: the settings dialog never shows the
        LDA fields.
        """
        from pyrate_ta.settings import LDARegulariser, Regularisation, get_settings

        s = get_settings()
        maxent = s.lda_regulariser == LDARegulariser.MAXENT

        # Regulariser first: it (re)populates the strength-method list used below and
        # loads the manual-strength spin box from the per-regulariser values.
        self._lda_alpha_values = {"tik": float(s.lda_alpha), "maxent": float(s.lda_lambda)}
        reg_combo = getattr(self, "LDARegulariserCombo", None)
        if reg_combo is not None:
            reg_combo.blockSignals(True)
            reg_combo.setCurrentIndex(1 if maxent else 0)
            reg_combo.blockSignals(False)
        self._lda_prev_maxent = None
        self._on_lda_regulariser_changed()
        nef_spin = getattr(self, "LDANEFDoubleSpinBox", None)
        if nef_spin is not None:
            nef_spin.setValue(float(s.lda_nef))

        # Grid density
        spin = getattr(self, "LDAPointsPerDecadeSpinBox", None)
        if spin is not None:
            spin.setValue(int(s.lda_points_per_decade))

        # Tau range
        tmin_spin = getattr(self, "LDATauMinDoubleSpinBox", None)
        if tmin_spin is not None and s.lda_tau_min is not None:
            tmin_spin.setValue(float(s.lda_tau_min))

        tmax_spin = getattr(self, "LDATauMaxDoubleSpinBox", None)
        if tmax_spin is not None and s.lda_tau_max is not None:
            tmax_spin.setValue(float(s.lda_tau_max))

        # Regularisation method
        alpha_combo = getattr(self, "LDAAlphaCombo", None)
        if alpha_combo is not None:
            reg = s.lda_regularisation
            # Map Regularisation enum -> combo text substring
            target = {
                Regularisation.LCURVE: "L-curve",
                Regularisation.GCV: "GCV",
                Regularisation.FIXED: "Fixed",
                Regularisation.BAYESIAN: "Bayes" if maxent else "L-curve",
                Regularisation.DISCREPANCY: "discrepancy" if maxent else "Morozov",
            }.get(reg, "L-curve")
            for i in range(alpha_combo.count()):
                if target.lower() in alpha_combo.itemText(i).lower():
                    alpha_combo.setCurrentIndex(i)
                    break

        # Fixed strength value (alpha for Tikhonov, lambda for MaxEnt)
        alpha_val_spin = getattr(self, "LDAAlphaValueDoubleSpinBox", None)
        if alpha_val_spin is not None:
            alpha_val_spin.setValue(float(s.lda_lambda if maxent else s.lda_alpha))

        # Non-negative constraint & constant offset options
        nn_chk = getattr(self, "LDANonNegativeCheckBox", None)
        if nn_chk is not None:
            nn_chk.setChecked(bool(s.lda_non_negative))
        const_chk = getattr(self, "LDAConstantOffsetCheckBox", None)
        if const_chk is not None:
            const_chk.setChecked(bool(s.lda_constant_offset))
        pen_off_chk = getattr(self, "LDAPenaliseOffsetCheckBox", None)
        if pen_off_chk is not None:
            pen_off_chk.setChecked(bool(s.lda_penalise_offset))
        self._on_lda_constant_offset_toggled()

        dyn_chk = getattr(self, "LDADynamicalContentCheckBox", None)
        if dyn_chk is not None:
            dyn_chk.setChecked(bool(s.lda_dynamical_content))
        inv_chk = getattr(self, "LDAInvertSignCheckBox", None)
        if inv_chk is not None:
            inv_chk.setChecked(bool(s.lda_invert_sign))
        crop_chk = getattr(self, "LDACropTauCheckBox", None)
        if crop_chk is not None:
            crop_chk.setChecked(bool(s.lda_crop_tau))

        avg_chk = getattr(self, "LDAAverageLambdaCheckBox", None)
        if avg_chk is not None:
            avg_chk.setChecked(bool(s.lda_maxent_average))
        self._on_lda_alpha_method_changed()
        self._set_lda_widgets_enabled(getattr(self, "lda_result", None) is not None)

    def _lda_is_maxent(self) -> bool:
        """True when the regulariser combo selects the sign-unrestricted MaxEnt regulariser."""
        combo = getattr(self, "LDARegulariserCombo", None)
        return combo is not None and combo.currentIndex() == 1

    def _on_lda_regulariser_changed(self, *_args) -> None:
        """Switch the strength-method list and enable the controls that apply to the regulariser.

        Tikhonov uses the penalty operator, alpha and the non-negative option; MaxEnt uses the
        nonlinearity enhancement factor and lambda (Lorenz-Fonfria & Kandori's convention).
        """
        maxent = self._lda_is_maxent()
        alpha_combo = getattr(self, "LDAAlphaCombo", None)
        val_spin = getattr(self, "LDAAlphaValueDoubleSpinBox", None)
        was_maxent = getattr(self, "_lda_prev_maxent", None)
        if was_maxent == maxent and was_maxent is not None:
            return

        if alpha_combo is not None:
            if not hasattr(self, "_lda_tik_alpha_items"):
                self._lda_tik_alpha_items = [alpha_combo.itemText(i) for i in range(alpha_combo.count())]
            alpha_combo.blockSignals(True)
            alpha_combo.clear()
            alpha_combo.addItems(list(_MAXENT_ALPHA_ITEMS) if maxent else self._lda_tik_alpha_items)
            alpha_combo.setCurrentIndex(0)
            alpha_combo.blockSignals(False)

        if val_spin is not None:
            saved = getattr(self, "_lda_alpha_values", {})
            if was_maxent is not None:
                saved["maxent" if was_maxent else "tik"] = val_spin.value()
            self._lda_alpha_values = saved
            if maxent:
                val_spin.setRange(1e-3, 1e9)
                val_spin.setDecimals(3)
                val_spin.setSingleStep(10.0)
                val_spin.setValue(saved.get("maxent", 100.0))
            else:
                val_spin.setRange(1e-6, 1e5)
                val_spin.setDecimals(6)
                val_spin.setSingleStep(0.01)
                val_spin.setValue(saved.get("tik", 0.01))
        self._lda_prev_maxent = maxent

        for name in ("LDAPenaltyLabel", "LDAPenaltyCombo", "LDANonNegativeCheckBox"):
            w = getattr(self, name, None)
            if w is not None:
                w.setEnabled(not maxent)
        for name in ("LDANEFLabel", "LDANEFDoubleSpinBox"):
            w = getattr(self, name, None)
            if w is not None:
                w.setEnabled(maxent)
        nn_chk = getattr(self, "LDANonNegativeCheckBox", None)
        if nn_chk is not None and maxent:
            nn_chk.setChecked(False)
        lbl = getattr(self, "LDAAlphaLabel", None)
        if lbl is not None:
            lbl.setText("\u03bb method:" if maxent else "\u03b1 method:")
        vlbl = getattr(self, "LDAAlphaValueLabel", None)
        if vlbl is not None:
            vlbl.setText("Manual \u03bb:" if maxent else "Manual \u03b1:")
        self._on_lda_alpha_method_changed()

    def _on_lda_alpha_method_changed(self, *_args) -> None:
        """Enable Manual alpha spinbox for Manual/Fixed, and lambda averaging for Bayesian MaxEnt."""
        alpha_combo = getattr(self, "LDAAlphaCombo", None)
        alpha_val_spin = getattr(self, "LDAAlphaValueDoubleSpinBox", None)
        alpha_val_lbl = getattr(self, "LDAAlphaValueLabel", None)
        txt = alpha_combo.currentText().lower() if alpha_combo is not None else ""
        is_manual = ("manual" in txt) or ("fixed" in txt)
        if alpha_val_spin is not None:
            alpha_val_spin.setEnabled(is_manual)
        if alpha_val_lbl is not None:
            alpha_val_lbl.setEnabled(is_manual)
        avg_chk = getattr(self, "LDAAverageLambdaCheckBox", None)
        if avg_chk is not None:
            maxent = self._lda_is_maxent()
            allow_avg = maxent and _alpha_method_from_text(txt, maxent) == "bayes"
            avg_chk.setEnabled(allow_avg)
            if not allow_avg:
                avg_chk.setChecked(False)

    def _on_lda_constant_offset_toggled(self, *_args) -> None:
        """Enable offset regularisation checkbox only when constant offset is active."""
        const_chk = getattr(self, "LDAConstantOffsetCheckBox", None)
        pen_chk = getattr(self, "LDAPenaliseOffsetCheckBox", None)
        if pen_chk is None:
            return
        has_offset = bool(const_chk is not None and const_chk.isChecked())
        has_ds = getattr(self, "dataset", None) is not None
        pen_chk.setEnabled(has_ds and has_offset)
        if not has_offset:
            pen_chk.setChecked(False)

    def _set_lda_widgets_enabled(self, on: bool) -> None:
        """Enable or disable the post-LDA plot, Explorer view and export buttons."""
        from ..mw_common import _LDA_ONLY_WIDGETS, _TOOLTIPS

        res = getattr(self, "lda_result", None)
        has_offset = bool(on and res is not None and getattr(res, "offset_spectrum", None) is not None)
        has_fit = bool(on and res is not None and getattr(res, "D_fit", None) is not None)

        if not on:
            data_btn = getattr(self, "LDAShowDataButton", None)
            if data_btn is not None:
                data_btn.setChecked(True)

        for name in _LDA_ONLY_WIDGETS:
            w = getattr(self, name, None)
            if w is None:
                continue
            if name == "PlotLDAOffsetButton":
                w.setEnabled(has_offset)
                if not on:
                    w.setToolTip("Run LDA first")
                elif not has_offset:
                    w.setToolTip("Enable constant offset a0(lambda) and run LDA to inspect it")
                else:
                    w.setToolTip(_TOOLTIPS.get(name, ""))
            elif name in ("PlotLDATrioButton", "LDAShowFitButton", "LDAShowResidualsButton"):
                w.setEnabled(has_fit)
                if not on:
                    w.setToolTip("Run LDA first")
                elif not has_fit:
                    w.setToolTip("This LDA session has no reconstructed fit surface")
                else:
                    w.setToolTip(_TOOLTIPS.get(name, ""))
            else:
                w.setEnabled(bool(on))
                w.setToolTip(_TOOLTIPS.get(name, "") if on else "Run LDA first")
        if hasattr(self, "_sync_script_export_actions"):
            self._sync_script_export_actions()


    def run_lda_from_gui(self):
        """Triggered by the 'Run LDA' button."""
        if getattr(self, "dataset", None) is None:
            QMessageBox.information(
                self,
                "No dataset",
                "Load a dataset before running Lifetime Density Analysis.",
            )
            return


        # Read controls if available, otherwise fall back to defaults
        spin = getattr(self, "LDAPointsPerDecadeSpinBox", None)
        ppd = float(spin.value()) if spin is not None else 20.0

        maxent = self._lda_is_maxent()
        nef_spin = getattr(self, "LDANEFDoubleSpinBox", None)
        nef = float(nef_spin.value()) if nef_spin is not None else 2.0

        pen_combo = getattr(self, "LDAPenaltyCombo", None)
        penalty = "d2"
        if pen_combo is not None:
            txt = pen_combo.currentText().lower()
            if "1st" in txt:
                penalty = "d1"
            elif "ridge" in txt or "identity" in txt:
                penalty = "ridge"

        alpha_combo = getattr(self, "LDAAlphaCombo", None)
        alpha_val_spin = getattr(self, "LDAAlphaValueDoubleSpinBox", None)
        alpha_method = "lcurve"
        alpha = "auto"
        if alpha_combo is not None:
            alpha_method = _alpha_method_from_text(alpha_combo.currentText(), maxent)
            if alpha_method == "manual":
                default_val = 100.0 if maxent else 0.01
                alpha = float(alpha_val_spin.value()) if alpha_val_spin is not None else default_val

        tmin_spin = getattr(self, "LDATauMinDoubleSpinBox", None)
        tmax_spin = getattr(self, "LDATauMaxDoubleSpinBox", None)
        tmin = float(tmin_spin.value()) if tmin_spin is not None else 0.0
        tmax = float(tmax_spin.value()) if tmax_spin is not None else 0.0
        tau_range = (tmin, tmax) if (tmin > 0 and tmax > tmin) else None

        ca_chk = getattr(self, "LDACoherentArtifactCheckBox", None)
        if ca_chk is not None:
            use_ca = ca_chk.isChecked()
        else:
            disc_ca = getattr(self, "CoherentArtifactCheckBox", None)
            use_ca = disc_ca.isChecked() if disc_ca is not None else False

        svd_spin = getattr(self, "LDASVDFilterSpinBox", None)
        svd_comps = int(svd_spin.value()) if svd_spin is not None else 0

        nn_chk = getattr(self, "LDANonNegativeCheckBox", None)
        non_neg = (nn_chk.isChecked() if nn_chk is not None else False) and not maxent

        const_chk = getattr(self, "LDAConstantOffsetCheckBox", None)
        const_off = bool(const_chk.isChecked()) if const_chk is not None else False
        pen_off_chk = getattr(self, "LDAPenaliseOffsetCheckBox", None)
        pen_off = bool(pen_off_chk.isChecked()) if (pen_off_chk is not None and const_off) else False

        boot_spin = getattr(self, "LDABootstrapSpinBox", None)
        n_boot = int(boot_spin.value()) if boot_spin is not None else 0

        peaks_chk = getattr(self, "LDAPeaksCheckBox", None)
        find_pks = peaks_chk.isChecked() if peaks_chk is not None else False

        avg_chk = getattr(self, "LDAAverageLambdaCheckBox", None)
        maxent_avg = bool(avg_chk is not None and avg_chk.isChecked()) and maxent and alpha_method == "bayes"

        # Restrict fit to display limits (always call fit_limits so unchecked fits full dataset)
        restrict_chk = getattr(self, "LDARestrictFitCheckBox", None)
        restrict = bool(restrict_chk is not None and restrict_chk.isChecked())
        if hasattr(self, "fit_limits"):
            delay_range, probe_range = self.fit_limits(restrict=restrict)
        else:
            delay_range, probe_range = None, None

        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QProgressDialog

        progress = QProgressDialog("Running Lifetime Density Analysis...", "Cancel", 0, 100, self)
        progress.setWindowTitle("PyRATE-TA")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(300)
        progress.setAutoClose(True)
        progress.setValue(0)
        progress.show()
        QApplication.processEvents()

        class _LDACancelled(Exception):
            pass

        def progress_cb(current: int, total: int, msg: str) -> None:
            if progress.wasCanceled():
                raise _LDACancelled("LDA cancelled by user")
            progress.setMaximum(total)
            progress.setValue(current)
            progress.setLabelText(f"Lifetime Density Analysis:\n{msg}")
            QApplication.processEvents()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            from pyrate_ta.settings import get_settings

            self.statusBar().showMessage("Running Lifetime Density Analysis...")
            res = solve_lda(
                self.dataset,
                points_per_decade=ppd,
                tau_range=tau_range,
                penalty=penalty,
                alpha=alpha,
                alpha_method=alpha_method,
                coherent_artifact=use_ca,
                constant_offset=const_off,
                penalise_offset=pen_off,
                svd_components=svd_comps,
                non_negative=non_neg,
                n_bootstraps=n_boot,
                find_peaks=find_pks,
                delay_range=delay_range,
                probe_range=probe_range,
                regulariser="maxent" if maxent else "tikhonov",
                nef=nef,
                maxent_average=maxent_avg,
                maxent_prior=str(get_settings().lda_maxent_prior),
                callback=progress_cb,
            )
            if res.source is None and getattr(self, "_current_path", None):
                res.source = str(self._current_path)
            self.lda_result = res
            self._set_lda_widgets_enabled(True)
            self.statusBar().showMessage(res.summary())

            # Render inline plots and Explorer overlays/views if widgets exist
            self._render_lda_plots(res)
            if hasattr(self, "render_all"):
                self.render_all()

            # Pop out 2D Lifetime Map figure window automatically
            self.popout_lda_map()
        except _LDACancelled:
            self.statusBar().showMessage("LDA cancelled", 4000)
            logger.info("LDA cancelled by the user.")
            return
        except Exception as err:
            logger.exception("LDA solve failed: %s", err)
            QMessageBox.critical(self, "LDA Error", f"Lifetime Density Analysis failed:\n{err}")
            return
        finally:
            QApplication.restoreOverrideCursor()
            if progress is not None:
                progress.close()

    def _lda_metric(self) -> str:
        """Selected metric for 1D integrated dynamics: 'dynamical_content' or 'abs'."""
        dyn_chk = getattr(self, "LDADynamicalContentCheckBox", None)
        return "dynamical_content" if (dyn_chk is not None and dyn_chk.isChecked()) else "abs"

    def _lda_annotate_centroids(self) -> bool:
        """Whether 'Auto-detect lifetime peak centroids' is checked."""
        chk = getattr(self, "LDAPeaksCheckBox", None)
        return bool(chk is not None and chk.isChecked())

    def _lda_invert_sign(self) -> bool:
        """Whether the 2D LDA map sign is inverted (-S)."""
        chk = getattr(self, "LDAInvertSignCheckBox", None)
        return bool(chk is not None and chk.isChecked())

    def _lda_crop_tau(self) -> bool:
        """Whether the plotted tau axis is cropped to the fitted delay span."""
        chk = getattr(self, "LDACropTauCheckBox", None)
        return bool(chk is not None and chk.isChecked())

    def _asinh_params(self) -> tuple[bool, float]:
        """(asinh_enabled, asinh_pct) inherited from the plot controls panel."""
        asinh = False
        asinh_pct = 5.0
        if hasattr(self, "plot_controls") and self.plot_controls is not None:
            chk = getattr(self.plot_controls, "arcsinh_chk", None)
            if chk is not None:
                asinh = chk.isChecked()
            pct_spin = getattr(self.plot_controls, "arcsinh_pct", None)
            if pct_spin is not None:
                asinh_pct = float(pct_spin.value())
        else:
            try:
                s = pm.get_settings()
                asinh_pct = float(getattr(s, "asinh_pct", 5.0))
            except Exception:
                pass
        return asinh, asinh_pct

    def popout_lda_map(self):
        """Open the 2D Lifetime Density Map & Integrated Dynamics in its own figure window."""
        res = getattr(self, "lda_result", None)
        if res is None:
            QMessageBox.information(
                self, "No LDA Result", "Run Lifetime Density Analysis first."
            )
            return
        import matplotlib.pyplot as plt
        import pymorgan as pm

        pm.apply_style()
        discrete_taus = self.fit_result.taus if getattr(self, "fit_result", None) is not None else None
        metric = self._lda_metric()
        asinh, asinh_pct = self._asinh_params()
        annotate_centroids = self._lda_annotate_centroids()
        res_axes = plot_lda_map(
            res,
            discrete_taus=discrete_taus,
            metric=metric,
            annotate_centroids=annotate_centroids,
            asinh=asinh,
            asinh_pct=asinh_pct,
            invert_sign=self._lda_invert_sign(),
            crop_to_delays=self._lda_crop_tau(),
        )
        fig = res_axes[0].figure if isinstance(res_axes, tuple) else res_axes.figure
        fig.tight_layout()
        plt.show(block=False)

    def popout_l_curve(self):
        """Open the L-Curve plot in its own figure window."""
        res = getattr(self, "lda_result", None)
        if res is None:
            QMessageBox.information(
                self, "No LDA Result", "Run Lifetime Density Analysis first."
            )
            return
        import matplotlib.pyplot as plt
        import pymorgan as pm

        pm.apply_style()
        if getattr(res, "regulariser", "tikhonov") == "maxent":
            fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
            plot_l_curve(res, ax=ax)
            plot_evidence(res, ax=ax2)
        else:
            fig, ax = plt.subplots(figsize=(6, 5))
            plot_l_curve(res, ax=ax)
        fig.tight_layout()
        plt.show(block=False)

    def popout_lda_slice(self):
        """Plot 1D slice(s) of S(tau) at selected probe position(s).

        Inherits probe cuts from interactive picking or the selection dialog, normalisation
        from PP_NormaliseCheckBox, and probe unit formatting.
        """
        res = getattr(self, "lda_result", None)
        if res is None:
            QMessageBox.information(
                self, "No LDA Result", "Run Lifetime Density Analysis first."
            )
            return

        if hasattr(self, "_interactive") and self._interactive():
            self._pick_lda_slice()
            return

        cuts = self._ask_cuts("kinetics") if hasattr(self, "_ask_cuts") else None
        if not cuts:
            if hasattr(self, "_cut") and self._cut is not None and len(self._cut) > 0:
                cuts = [self._cut[0]]
            elif hasattr(self, "_auto_wavelengths"):
                cuts = self._auto_wavelengths()
            else:
                probe_arr = res.probe if res.probe is not None else np.arange(res.S_map.shape[0])
                cuts = [float(probe_arr[len(probe_arr) // 2])]

        self._plot_lda_slice(cuts)

    def _pick_lda_slice(self):
        """Interactive picking of probe positions on the contour for LDA slice."""
        from pymorgan.gui.picker import ContourPicker

        res = getattr(self, "lda_result", None)
        if res is None:
            return

        ax = (
            self.axis("main")
            if (hasattr(self, "axis") and getattr(self, "_axes", None))
            else getattr(getattr(self, "PlotArea", None), "ax", None)
        )
        if ax is None:
            return

        if hasattr(self, "statusBar") and self.statusBar():
            self.statusBar().showMessage(
                "Interactive LDA slice: left-click to add probe positions, right-click to remove, "
                "Enter to plot, Esc to cancel."
            )

        def done(values):
            self._picker = None
            if not values:
                if hasattr(self, "statusBar") and self.statusBar():
                    self.statusBar().showMessage("Interactive selection cancelled.")
                return
            if hasattr(self, "statusBar") and self.statusBar():
                self.statusBar().clearMessage()
            self._plot_lda_slice(values)

        canvas = getattr(getattr(self, "PlotArea", None), "canvas", None)
        if canvas is not None:
            self._picker = ContourPicker(canvas, ax, "x", done).start()

    def _plot_lda_slice(self, cuts: list[float]):
        """Render 1D LDA slice figure for given probe cuts."""
        res = getattr(self, "lda_result", None)
        if res is None or not cuts:
            return
        import matplotlib.pyplot as plt
        import pymorgan as pm

        probe_arr = res.probe if res.probe is not None else np.arange(res.S_map.shape[0])
        norm = self._norm() if hasattr(self, "_norm") else False

        style = "()"
        try:
            style = str(getattr(pm.get_settings(), "label_style", "()"))
        except Exception:
            pass

        units = getattr(res, "units", {}) or {}
        time_unit = units.get("unitsT_ltx") or units.get("time_unit") or ""
        probe_unit = units.get("unitsL_ltx") or units.get("probe_unit") or ""
        units_z_lbl = units.get("unitsZ_lbl") or units.get("signal_name") or "Amplitude"
        units_z_ltx = units.get("unitsZ_ltx") or units.get("signal_unit") or "mOD"

        def _fmt_lbl(lbl: str, u: str) -> str:
            if not u:
                return lbl
            match style:
                case "[]":
                    return f"{lbl} [{u}]"
                case "/":
                    return f"{lbl} / {u}"
                case _:
                    return f"{lbl} ({u})"

        pm.apply_style()
        fig, ax = plt.subplots(figsize=(7.5, 5))

        # Standard zero line following PyMORGAN
        ax.axhline(0, color="0.75", linewidth=0.75)

        for p_val in cuts:
            idx = int(np.argmin(np.abs(probe_arr - p_val)))
            slice_data = res.S_map[idx, :]
            if norm and np.max(np.abs(slice_data)) > 0:
                slice_data = slice_data / np.max(np.abs(slice_data))

            label_str = f"{probe_arr[idx]:.4g} {probe_unit}".strip()
            ax.plot(res.tau_grid, slice_data, "o-", label=label_str, markersize=3.5, linewidth=1.5)

        ylabel = "Normalised amplitude" if norm else _fmt_lbl(units_z_lbl, units_z_ltx)
        xlabel = _fmt_lbl(r"Lifetime $\tau$", time_unit)

        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(r"Lifetime Distribution $S(\tau)$")
        ax.legend(loc="best")
        fig.tight_layout()
        plt.show(block=False)

    def popout_lda_offset(self):
        """Open the fitted constant offset spectrum a0(lambda) in its own window."""
        res = getattr(self, "lda_result", None)
        if res is None or getattr(res, "offset_spectrum", None) is None:
            QMessageBox.information(
                self,
                "No Offset Spectrum",
                "Run LDA with 'Include constant offset a0(lambda)' enabled first.",
            )
            return
        import matplotlib.pyplot as plt
        import pymorgan as pm

        pm.apply_style()
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        plot_lda_offset(res, ax=ax)
        fig.tight_layout()
        plt.show(block=False)

    def popout_lda_trio(self):
        """Open the 3-column Data+Fit+Residuals contour comparison for the LDA result."""
        res = getattr(self, "lda_result", None)
        if res is None or getattr(res, "D_fit", None) is None:
            QMessageBox.information(
                self,
                "No LDA Fit Surface",
                "Run Lifetime Density Analysis first to inspect Data, Fit and Residuals.",
            )
            return
        if getattr(self, "dataset", None) is None:
            QMessageBox.information(
                self,
                "No Dataset",
                "Load the corresponding dataset before opening Data+Fit+Residuals.",
            )
            return
        import matplotlib.pyplot as plt
        import pymorgan as pm

        from pyrate_ta.plot.matrix import plot_data_fit_residuals

        pm.apply_style()
        pc = getattr(self, "plot_controls", None)
        kwargs = pc.contour_kwargs() if pc is not None else {}
        plot_data_fit_residuals(res, self.dataset, **kwargs)
        plt.show(block=False)

    def _render_lda_plots(self, res):
        """Draw the 2D lifetime map and L-curve on GUI canvases if available."""
        lda_map_widget = getattr(self, "LDAMapPlot", None)
        lcurve_widget = getattr(self, "LCCurvePlot", None)

        discrete_taus = self.fit_result.taus if getattr(self, "fit_result", None) is not None else None

        if lda_map_widget is not None and hasattr(lda_map_widget, "figure"):
            lda_map_widget.figure.clear()
            ax = lda_map_widget.figure.add_subplot(111)
            metric = self._lda_metric()
            asinh, asinh_pct = self._asinh_params()
            annotate_centroids = self._lda_annotate_centroids()
            plot_lda_map(
                res,
                ax=ax,
                discrete_taus=discrete_taus,
                metric=metric,
                annotate_centroids=annotate_centroids,
                asinh=asinh,
                asinh_pct=asinh_pct,
                invert_sign=self._lda_invert_sign(),
                crop_to_delays=self._lda_crop_tau(),
            )
            lda_map_widget.draw()

        if lcurve_widget is not None and hasattr(lcurve_widget, "figure"):
            lcurve_widget.figure.clear()
            ax = lcurve_widget.figure.add_subplot(111)
            plot_l_curve(res, ax=ax)
            lcurve_widget.draw()

    # ------------------------------------------------------------------ #
    #                     LDA session and export                         #
    # ------------------------------------------------------------------ #
    def _lda_default_dir_and_stem(self) -> tuple[str, str]:
        from pathlib import Path

        curr = getattr(self, "_current_path", None)
        res = getattr(self, "lda_result", None)
        src = curr or (res.source if res is not None else None)
        if src:
            p = Path(src)
            return str(p.parent), p.stem
        return self._get_dialog_dir(), "dataset"

    def save_lda_session(self):
        """Save the current LDA result as a ``.prlda`` session file."""
        import os
        from pathlib import Path

        from PyQt6.QtWidgets import QFileDialog

        from pyrate_ta.io.lda_session import save_lda

        res = getattr(self, "lda_result", None)
        if res is None:
            QMessageBox.information(self, "No LDA Result", "Run Lifetime Density Analysis first.")
            return
        folder, stem = self._lda_default_dir_and_stem()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save LDA session",
            os.path.join(folder, f"{stem}_LDA.prlda"),
            "PyRATE LDA session (*.prlda);;All files (*)",
        )
        if not path:
            return
        self._last_dir = str(Path(path).parent)
        if res.source is None and getattr(self, "_current_path", None):
            res.source = str(self._current_path)
        try:
            saved = save_lda(path, res)
            self.statusBar().showMessage(f"LDA session saved to {saved}")
        except Exception as exc:
            logger.exception("Saving the LDA session failed")
            QMessageBox.warning(self, "Save failed", f"Failed to save the LDA session: {exc}")

    def load_lda_session(self):
        """Reopen a ``.prlda`` session; the result replaces the current LDA result."""
        from pathlib import Path

        from PyQt6.QtWidgets import QFileDialog

        from pyrate_ta.io.lda_session import load_lda

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load LDA session",
            self._lda_default_dir_and_stem()[0],
            "PyRATE LDA session (*.prlda);;All files (*)",
        )
        if not path:
            return
        self._last_dir = str(Path(path).parent)
        try:
            res = load_lda(path)
        except Exception as exc:
            logger.exception("Loading the LDA session failed")
            QMessageBox.warning(self, "Load failed", f"Failed to load the LDA session: {exc}")
            return
        self.apply_lda_result(res)
        self.statusBar().showMessage(f"LDA session loaded: {Path(path).name} - {res.summary()}")

    def apply_lda_result(self, res) -> None:
        """Install an LDA result (e.g. a reopened session): widgets, plots and controls."""
        self.lda_result = res
        self._set_lda_widgets_enabled(True)
        self._set_lda_controls_from_result(res)
        try:
            self._render_lda_plots(res)
            if getattr(self, "dataset", None) is not None and hasattr(self, "render_all"):
                self.render_all()
        except Exception:
            logger.exception("Rendering the LDA plots failed")

    def _set_lda_controls_from_result(self, res) -> None:
        """Mirror the settings a result was produced with in the LDA tab widgets."""
        maxent = getattr(res, "regulariser", "tikhonov") == "maxent"
        combo = getattr(self, "LDARegulariserCombo", None)
        if combo is not None and combo.currentIndex() != int(maxent):
            combo.setCurrentIndex(int(maxent))
            self._on_lda_regulariser_changed()
        spin = getattr(self, "LDAPointsPerDecadeSpinBox", None)
        if spin is not None and np.isfinite(res.points_per_decade):
            ppd_val = max(spin.minimum(), min(spin.maximum(), int(round(res.points_per_decade))))
            spin.setValue(ppd_val)
        nef_spin = getattr(self, "LDANEFDoubleSpinBox", None)
        if nef_spin is not None and maxent and res.nef is not None:
            nef_spin.setValue(float(res.nef))
        avg_chk = getattr(self, "LDAAverageLambdaCheckBox", None)
        if avg_chk is not None:
            avg_chk.setChecked(bool(getattr(res, "alpha_averaged", False)) and maxent)
        const_chk = getattr(self, "LDAConstantOffsetCheckBox", None)
        if const_chk is not None:
            const_chk.setChecked(bool(getattr(res, "constant_offset", False)))
        pen_off_chk = getattr(self, "LDAPenaliseOffsetCheckBox", None)
        if pen_off_chk is not None:
            pen_off_chk.setChecked(bool(getattr(res, "penalise_offset", False)))
        self._on_lda_constant_offset_toggled()
        if not maxent:
            pen = getattr(self, "LDAPenaltyCombo", None)
            key = {"d2": "2nd", "d1": "1st", "ridge": "ridge"}.get(str(res.penalty), "")
            if pen is not None and key:
                for i in range(pen.count()):
                    if key in pen.itemText(i).lower():
                        pen.setCurrentIndex(i)
                        break

    def export_lda_results(self):
        """Export map, lifetime profile, scan, summary report and session into a folder."""
        from pathlib import Path

        from PyQt6.QtWidgets import QFileDialog

        from pyrate_ta.io.lda_session import export_lda_results

        res = getattr(self, "lda_result", None)
        if res is None:
            QMessageBox.information(self, "No LDA Result", "Run Lifetime Density Analysis first.")
            return
        folder, stem = self._lda_default_dir_and_stem()
        target = QFileDialog.getExistingDirectory(self, "Export LDA results to folder", folder)
        if not target:
            return
        self._last_dir = target
        if res.source is None and getattr(self, "_current_path", None):
            res.source = str(self._current_path)
        try:
            paths = export_lda_results(res, target, stem=stem)
        except Exception as exc:
            logger.exception("Exporting the LDA results failed")
            QMessageBox.warning(self, "Export failed", f"Failed to export the LDA results: {exc}")
            return
        written = [p for p in paths if p is not None]
        QMessageBox.information(
            self,
            "Export complete",
            "LDA results written to\n\n" + str(Path(target)) + "\n\n" + "\n".join(p.name for p in written),
        )
        self.statusBar().showMessage(f"Exported {len(written)} LDA files to {target}")

    def save_lda_map_pdat(self):
        """Export the fitted 2D LDA map S(tau, lambda) as a PyMORGAN PDAT dataset file."""
        import os
        from pathlib import Path

        from PyQt6.QtWidgets import QFileDialog, QMessageBox

        res = getattr(self, "lda_result", None)
        if res is None:
            QMessageBox.information(
                self,
                "No LDA Result",
                "Run Lifetime Density Analysis first before saving the map.",
            )
            return

        default_dir = self._get_dialog_dir()
        default_name = "dataset_LDA_MAP.pdat"
        curr_path = getattr(self, "_current_path", None)
        if curr_path:
            default_name = Path(curr_path).stem + "_LDA_MAP.pdat"
            default_dir = str(Path(curr_path).parent)

        default_path = os.path.join(default_dir, default_name)

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save fitted LDA Map as PDAT",
            default_path,
            "PDAT (*.pdat);;All files (*)",
        )
        if not path:
            return
        self._last_dir = str(Path(path).parent)

        try:
            saved_path = res.to_pdat(path)
            QMessageBox.information(
                self,
                "Export complete",
                f"Fitted 2D LDA map successfully saved as PDAT:\n\n{saved_path}",
            )
            self.statusBar().showMessage(f"Exported LDA Map PDAT to {saved_path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", f"Failed to save LDA map PDAT: {exc}")

    def show_lda_citations(self):
        """Show dialog listing recommended literature citations for active/fitted LDA algorithms."""
        from PyQt6.QtWidgets import QMessageBox

        from pyrate_ta.results.lda_result import LDAResult

        res = getattr(self, "lda_result", None)
        if res is None:
            maxent = self._lda_is_maxent()
            alpha_combo = getattr(self, "LDAAlphaCombo", None)
            alpha_method = (
                _alpha_method_from_text(alpha_combo.currentText(), maxent)
                if alpha_combo is not None
                else ("chi2" if maxent else "lcurve")
            )
            svd_spin = getattr(self, "LDASVDFilterSpinBox", None)
            nn_chk = getattr(self, "LDANonNegativeCheckBox", None)
            boot_spin = getattr(self, "LDABootstrapSpinBox", None)
            const_chk = getattr(self, "LDAConstantOffsetCheckBox", None)
            res = LDAResult(
                tau_grid=np.asarray([1.0], dtype=float),
                S_map=np.zeros((1, 1), dtype=float),
                alpha_opt=1.0,
                regulariser="maxent" if maxent else "tikhonov",
                alpha_method=alpha_method,
                svd_components=int(svd_spin.value()) if svd_spin is not None else 0,
                non_negative=bool(nn_chk.isChecked()) if (nn_chk is not None and not maxent) else False,
                n_bootstraps=int(boot_spin.value()) if boot_spin is not None else 0,
                constant_offset=bool(const_chk.isChecked()) if const_chk is not None else False,
            )
        QMessageBox.information(self, "Literature Citations for LDA", res.format_citations())
