"""Headless PyQt6 tests for JointFitDialog (Layout A) and MainWindow joint wiring."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pymorgan as pm
import pytest

import pyrate_ta as pr


def _require_qt():
    try:
        from PyQt6.QtWidgets import QApplication  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"Qt runtime not available: {exc}")


@pytest.fixture(scope="module")
def qapp():
    _require_qt()
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _gauss(x: np.ndarray, x0: float, s: float, amp: float = 1.0) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - x0) / s) ** 2)


def _make_uvvis_trir_xps():
    rng = np.random.default_rng(11)
    taus = [2.0, 35.0]

    # UV-Vis (nm, ps)
    t_vis = np.concatenate([np.linspace(-0.8, 0.4, 14), np.geomspace(0.5, 300.0, 32)])
    p_vis = np.linspace(380.0, 660.0, 26)
    m_vis = pr.make_model("Sequential", 2, t0=0.04, irf_fwhm=0.12, coherent_artifact=True)
    C_vis = m_vis.concentrations(t_vis, taus=taus)
    S_vis = np.column_stack([_gauss(p_vis, 440.0, 25.0, 1.0), _gauss(p_vis, 540.0, 30.0, 0.8)])
    D_vis = C_vis[:, :2] @ S_vis.T + C_vis[:, 2:] @ np.ones((26, 3)).T * 0.15 + rng.normal(0, 0.01, (t_vis.size, 26))
    ds_vis = pm.Dataset1D(
        D_vis[:, :, None], t_vis, p_vis,
        {"unitsT_ltx": "ps", "unitsL_ltx": "nm", "unitsL_lbl": "Wavelength"},
        Zstdv=np.full((*D_vis.shape, 1), 0.01),
        source="uvvis.pdat",
    )

    # TRIR (cm^{-1}, ps, GSB)
    t_ir = np.concatenate([np.linspace(-0.8, 0.3, 10), np.geomspace(0.35, 300.0, 28)])
    p_ir = np.linspace(1880.0, 2080.0, 28)
    gs_ir = _gauss(p_ir, 2020.0, 7.0, 1.0)
    m_ir = pr.make_model("Sequential", 2, t0=0.0, irf_fwhm=0.16)
    C_ir = m_ir.concentrations(t_ir, taus=taus)
    S_ir = np.column_stack([
        _gauss(p_ir, 1950.0, 10.0, 1.5) - 2.0 * gs_ir,
        _gauss(p_ir, 1965.0, 10.0, 1.7) - 1.5 * gs_ir,
    ])
    D_ir = C_ir @ S_ir.T + rng.normal(0, 0.015, (t_ir.size, 28))
    ds_ir = pm.Dataset1D(
        D_ir[:, :, None], t_ir, p_ir,
        {"unitsT_ltx": "ps", "unitsL_ltx": "cm^{-1}", "unitsL_lbl": "Wavenumber"},
        Zstdv=np.full((*D_ir.shape, 1), 0.015),
        source="trir.pdat",
    )
    ds_ir.gs_spectrum = gs_ir
    ds_ir.gs_filename = "FTIR_GS.csv"

    # Sparse FEL trXPS (eV, fs, 9 delays)
    t_xps = np.array([200.0, 600.0, 1500.0, 4000.0, 10000.0, 30000.0, 80000.0, 200000.0, 350000.0])
    p_xps = np.linspace(282.0, 294.0, 20)
    m_xps = pr.make_model("Sequential", 2, t0=0.0, irf_fwhm=110.0)
    C_xps = m_xps.concentrations(t_xps, taus=[v * 1e3 for v in taus])
    S_xps = np.column_stack([_gauss(p_xps, 285.0, 0.8, 0.9), _gauss(p_xps, 289.0, 0.9, 1.1)])
    D_xps = C_xps @ S_xps.T + rng.normal(0, 0.01, (t_xps.size, 20))
    ds_xps = pm.Dataset1D(
        D_xps[:, :, None], t_xps, p_xps,
        {"unitsT_ltx": "fs", "unitsL_ltx": "eV", "unitsL_lbl": "Binding Energy"},
        Zstdv=np.full((*D_xps.shape, 1), 0.01),
        source="trxps.pdat",
    )
    return ds_vis, ds_ir, ds_xps


def test_layout_a_inspector_pfid_units_and_multichannel(qapp):
    from pyrate_ta.gui.joint_dialog import JointFitDialog

    ds_vis, ds_ir, ds_xps = _make_uvvis_trir_xps()
    dlg = JointFitDialog()
    dlg.show()
    qapp.processEvents()
    assert dlg.minimumSize().width() < 1200
    assert dlg.width() <= 1380
    assert dlg.datasets_table.columnCount() == 5
    assert dlg.SplitChannelsBtn.isVisible() is False

    dlg.add_dataset(ds_vis, label="UVVis", t0=0.02, fix_t0=False, irf_fwhm=0.1, fix_irf=False, coherent_artifact=True)
    dlg.add_dataset(ds_ir, label="TRIR", t_min=0.20, t0=0.0, fix_t0=True, irf_fwhm=0.16, fix_irf=True)
    dlg.add_dataset(ds_xps, label="trXPS", t0=0.0, irf_fwhm=110.0)

    # Row 0 -> nm / ps, no pFID banner
    dlg.datasets_table.selectRow(0)
    assert "(nm)" in dlg.lbl_probe_range.text()
    assert "(ps)" in dlg.lbl_delay_range.text()
    assert dlg.pfid_banner.isVisible() is False

    # Row 1 -> cm^-1 / ps + pFID rising-edge guard active
    dlg.datasets_table.selectRow(1)
    assert "cm⁻¹" in dlg.lbl_probe_range.text()
    assert dlg.pfid_banner.isVisible() is True
    assert dlg.ins_fix_t0.isChecked() and not dlg.ins_fix_t0.isEnabled()
    assert dlg.ins_fix_irf.isChecked() and not dlg.ins_fix_irf.isEnabled()
    assert not dlg.ins_artifact.isChecked() and not dlg.ins_artifact.isEnabled()

    # Row 2 -> eV / fs
    dlg.datasets_table.selectRow(2)
    assert "(eV)" in dlg.lbl_probe_range.text()
    assert "(fs)" in dlg.lbl_delay_range.text()

    # Bidirectional edit in Inspector propagates back to row state
    dlg.ins_label.setText("FEL_XPS_1")
    dlg._commit_inspector_to_row()
    assert dlg.datasets_table.item(2, 1).text() == "FEL_XPS_1"

    # Adding a 2-detector Dataset1D reveals Split Multi-Channel File button and splits cleanly
    Z2 = np.stack([ds_vis.Z[:, :, 0], 0.5 * ds_vis.Z[:, :, 0]], axis=2)
    ds_dual = pm.Dataset1D(Z2, ds_vis.delays, ds_vis.probe, ds_vis.units, source="dual.pdat")
    dlg.clear_datasets()
    dlg.add_dataset(ds_dual, label="Dual")
    assert dlg.SplitChannelsBtn.isVisible() is True
    dlg.expand_detectors()
    assert len(dlg._entries) == 2
    assert [e.detector for e in dlg._entries] == [0, 1]
    dlg.close()


def test_joint_fit_gui_three_techniques_views_io_and_mainwindow(qapp, tmp_path):
    from pyrate_ta.gui.main_window import MainWindow

    ds_vis, ds_ir, ds_xps = _make_uvvis_trir_xps()
    mw = MainWindow()
    if hasattr(mw, "ExtraPlotsAfterFit_CheckBox"):
        mw.ExtraPlotsAfterFit_CheckBox.setChecked(False)
    mw.dataset = ds_vis
    mw._current_path = "uvvis.pdat"
    dlg = mw.open_joint_fit_dialog()
    assert dlg.AddMainDatasetBtn.isEnabled()

    # Configure Row 0 (UVVis from MainWindow) + Row 1 (TRIR) + Row 2 (trXPS)
    dlg.datasets_table.selectRow(0)
    dlg.ins_t0.setText("0.02")
    dlg.ins_fix_t0.setChecked(False)
    dlg.ins_irf.setText("0.11")
    dlg.ins_fix_irf.setChecked(False)
    dlg.ins_artifact.setChecked(True)
    dlg._commit_inspector_to_row()

    dlg.add_dataset(ds_ir, label="TRIR", t_min=0.20, t0=0.0, irf_fwhm=0.16)
    dlg.add_dataset(ds_xps, label="FEL_XPS", t0=0.0, irf_fwhm=110.0)
    dlg._populate_taus_table(taus=[1.8, 30.0])

    res = dlg.run_joint_fit(preview=False)
    assert res is not None and res.converged
    assert np.allclose(res.taus, [2.0, 35.0], rtol=0.15)

    # All Spectra defaults to side-by-side (1 x 3) and keeps all 3 distinct probe x-axis labels
    dlg.ViewAllSpectraBtn.setChecked(True)
    qapp.processEvents()
    assert dlg.all_spectra_layout_combo.isEnabled()
    assert dlg.share_y_chk.isEnabled()
    axes_all = [ax for ax in dlg.plot_area.figure.get_axes() if ax.get_visible()]
    assert len(axes_all) == 3
    assert axes_all[0].get_subplotspec().get_gridspec().get_geometry() == (1, 3)
    xlabels = [ax.get_xlabel() for ax in axes_all]
    assert "Wavelength" in xlabels[0] and "nm" in xlabels[0]
    assert "Wavenumber" in xlabels[1]
    assert "Binding Energy" in xlabels[2] and "eV" in xlabels[2]

    # Switch to stacked (3 x 1) and toggle Share Y
    idx_vert = dlg.all_spectra_layout_combo.findData("vertical")
    dlg.all_spectra_layout_combo.setCurrentIndex(idx_vert)
    dlg.share_y_chk.setChecked(True)
    qapp.processEvents()
    axes_vert = [ax for ax in dlg.plot_area.figure.get_axes() if ax.get_visible()]
    assert len(axes_vert) == 3
    assert axes_vert[0].get_subplotspec().get_gridspec().get_geometry() == (3, 1)
    dlg.share_y_chk.setChecked(False)
    idx_horiz = dlg.all_spectra_layout_combo.findData("horizontal")
    dlg.all_spectra_layout_combo.setCurrentIndex(idx_horiz)

    # TRIR Spectra + GSB, Concentrations, Landscape 3x1 Trio, Report
    dlg.view_dataset_combo.setCurrentIndex(1)
    dlg.ViewSpectraBtn.setChecked(True)
    dlg.recover_gsb_chk.setChecked(True)
    dlg.ViewConcBtn.setChecked(True)
    dlg.ViewTrioBtn.setChecked(True)
    # Only the 3 heatmap axes + 3 colorbars; bottom heatmap keeps Wavenumber xlabel
    trio_main_axes = [ax for ax in dlg.plot_area.figure.get_axes() if ax.get_subplotspec() is not None]
    assert len(trio_main_axes) == 3
    assert trio_main_axes[0].get_xlabel() == ""
    assert trio_main_axes[1].get_xlabel() == ""
    assert "Wavenumber" in trio_main_axes[2].get_xlabel()

    dlg.ViewReportBtn.setChecked(True)
    assert "joint sequential fit" in dlg.report_box.toPlainText().lower()

    # Dedicated Export EAS... / SAS... (combined wide CSV + .zip)
    assert dlg.ExportJointSpectraBtn.isEnabled()
    assert "EAS" in dlg.ExportJointSpectraBtn.text()
    spec_csv = dlg.export_joint_spectra_dialog(tmp_path / "all_eas.csv")
    assert spec_csv is not None and spec_csv.exists()
    spec_zip = dlg.export_joint_spectra_dialog(tmp_path / "all_eas.zip")
    assert spec_zip is not None and spec_zip.exists()

    # Save & reopen offline .prfit session preserves probe units
    prfit_path = dlg.save_joint_session_dialog(tmp_path / "tri_gui.prfit")
    assert prfit_path is not None and prfit_path.exists()
    reopened = dlg.open_joint_session_dialog(prfit_path)
    assert reopened is not None
    assert dlg._entries[1].probe_unit == "cm^{-1}"
    assert dlg._entries[2].probe_unit == "eV"

    # Export .zip and .py script + Send Selected to MainWindow
    paths = dlg.export_joint_results_dialog(tmp_path / "bundle.zip")
    assert paths.archive is not None and paths.archive.exists()
    sc_path = dlg.export_joint_script_dialog(tmp_path / "joint_run.py")
    assert sc_path is not None and sc_path.exists()
    assert len(dlg.copy_joint_script() or "") > 100

    dlg.view_dataset_combo.setCurrentIndex(1)
    dlg.send_selected_to_main_window()
    assert mw.fit_result is not None
    assert "TRIR" in (mw.fit_result.settings.get("label") or "") or mw.fit_result.n_components == 2

    dlg.close()
    mw.close()
    qapp.processEvents()
