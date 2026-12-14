"""Interactive GUI workspace for joint multi-dataset Global & Target fitting."""

from __future__ import annotations

import math
import os

os.environ.setdefault("QT_API", "pyqt6")

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymorgan as pm
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import pyrate_ta as pr

from ..helpers import format_lifetime, parse_lifetime
from ..log import get_logger
from .mw_common import FIT_METHODS, button_stylesheet

logger = get_logger(__name__)

# Compact 5-column dataset list indices (Layout A)
COL_LIST_IDX = 0
COL_LIST_LABEL = 1
COL_LIST_GRID = 2
COL_LIST_WINDOW = 3
COL_LIST_STATUS = 4

# Lifetime / rate table column indices (6 columns)
COL_TAU_PARAM = 0
COL_TAU_VAL = 1
COL_TAU_ERR = 2
COL_TAU_LB = 3
COL_TAU_UB = 4
COL_TAU_FIX = 5

_DEFAULT_TAUS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


@dataclass
class _DatasetRowEntry:
    """In-memory dataset, units, per-dataset parameters, and steady-state refs for one row."""

    dataset: Any | None = None
    path: str | None = None
    label: str = "dataset"
    detector: int = 0
    n_detectors: int = 1
    delay_range_text: str = ""
    probe_range_text: str = ""
    t_min_text: str = ""
    t0: float = 0.0
    t0_err: float | None = None
    fix_t0: bool = True
    irf_text: str = ""
    irf_err: float | None = None
    fix_irf: bool = True
    coherent_artifact: bool = False
    c0_text: str = ""
    eta_text: str = "1.0"
    eta_err: float | None = None
    fix_eta: bool = True
    weight_scale_text: str = "1.0"
    gs_spectrum: np.ndarray | None = None
    gs_path: str | None = None
    em_spectrum: np.ndarray | None = None
    em_path: str | None = None
    time_unit: str = "ps"
    probe_unit: str = ""
    probe_label: str = ""
    signal_unit: str = "mOD"
    info_override: str | None = None
    spectral_constraints: list[Any] = field(default_factory=list)
    share_probe_warp: bool = False
    apply_warp_to_gs: bool = True


class _FitCancelled(Exception):
    """Raised when the user presses Cancel in the progress dialog."""


def _ro_item(text: str, *, align_center: bool = False) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    if align_center:
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    return item


def _edit_item(text: str, *, align_center: bool = True) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if align_center:
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    return item


def _check_item(checked: bool) -> QTableWidgetItem:
    item = QTableWidgetItem()
    item.setFlags(
        Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
    )
    item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    return item


def _is_checked(table: QTableWidget, row: int, col: int) -> bool:
    item = table.item(row, col)
    return bool(item is not None and item.checkState() == Qt.CheckState.Checked)


def _cell_text(table: QTableWidget, row: int, col: int) -> str:
    item = table.item(row, col)
    return "" if item is None else item.text().strip()


def _compact_combo(combo: QComboBox, min_chars: int = 12) -> None:
    """Prevent long QComboBox items from inflating the window minimum width."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(min_chars)


def _format_unit_display(unit: str | None) -> str:
    """Format LaTeX-like unit strings cleanly for Qt labels."""
    if not unit:
        return ""
    s = str(unit).strip().replace("$", "").replace("\\mathrm", "")
    s = s.replace("cm^{-1}", "cm⁻¹").replace("cm^-1", "cm⁻¹")
    s = s.replace("\\mu", "µ").replace("{", "").replace("}", "")
    return s.strip()


def _format_unit_mpl(unit: str | None) -> str:
    """Format probe/time unit strings cleanly for Matplotlib titles."""
    if not unit:
        return ""
    raw = str(unit).strip()
    if "^{-1}" in raw or "^-1" in raw or "⁻¹" in raw:
        base = raw.replace("$", "").replace("\\mathrm", "").replace("{", "").replace("}", "")
        base = base.replace("⁻¹", "").replace("^-1", "").strip()
        return rf"{base}$^{{-1}}$"
    return _format_unit_display(raw)


def _format_range_tuple(pair) -> str:
    if pair is None:
        return ""
    a, b = pair
    s_a = "" if a is None else f"{float(a):.5g}"
    s_b = "" if b is None else f"{float(b):.5g}"
    return f"{s_a}, {s_b}"


def _parse_range_cell(text: str, field_name: str) -> tuple[float | None, float | None] | None:
    s = text.strip()
    if not s or s.lower() in ("auto", "all", "full", "none"):
        return None
    parts = [p.strip() for p in s.replace(";", ",").split(",")]
    if len(parts) != 2:
        raise ValueError(f"{field_name}: expected 'min, max' pair, got {text!r}")
    out: list[float | None] = []
    for p in parts:
        if not p or p.lower() in ("none", "auto", "full"):
            out.append(None)
        elif p.lower() in ("inf", "+inf"):
            out.append(np.inf)
        elif p.lower() == "-inf":
            out.append(-np.inf)
        else:
            out.append(float(p))
    return (out[0], out[1])


def _parse_c0_cell(text: str) -> np.ndarray | None:
    s = text.strip()
    if not s or s.lower() in ("default", "auto", "none"):
        return None
    vals = [float(p.strip()) for p in s.replace(";", ",").split(",") if p.strip()]
    if not vals:
        return None
    return np.asarray(vals, dtype=float)


def _is_rising_edge_clipped(entry: _DatasetRowEntry) -> bool:
    """True when t_min or delay lower bound excludes time-zero / the IRF rising edge."""
    t0 = float(entry.t0)
    try:
        irf = float(entry.irf_text) if entry.irf_text.strip() else 0.0
    except ValueError:
        irf = 0.0
    t_min_val: float | None = None
    if entry.t_min_text.strip() and entry.t_min_text.strip().lower() not in ("none", "auto"):
        try:
            t_min_val = float(entry.t_min_text)
        except ValueError:
            t_min_val = None
    dr_lo: float | None = None
    if entry.delay_range_text.strip():
        try:
            dr = _parse_range_cell(entry.delay_range_text, "delay_range")
            if dr is not None and dr[0] is not None and np.isfinite(dr[0]):
                dr_lo = float(dr[0])
        except ValueError:
            dr_lo = None

    ds_lo: float | None = None
    has_pre = False
    if entry.dataset is not None:
        delays = np.asarray(entry.dataset.delays, dtype=float).ravel()
        eff_lo = max([v for v in (dr_lo, t_min_val, float(np.nanmin(delays))) if v is not None])
        has_pre = bool(np.any(delays[(delays >= eff_lo) & np.isfinite(delays)] <= t0))
        ds_lo = eff_lo
    elif t_min_val is not None or dr_lo is not None:
        ds_lo = max([v for v in (dr_lo, t_min_val) if v is not None])
        has_pre = ds_lo <= t0

    if ds_lo is None:
        return False
    return (ds_lo > t0 + 0.5 * max(irf, 0.0)) and not has_pre


class JointFitDialog(QDialog):
    """Interactive Layout A dialog for Joint Multi-Dataset Global and Target fitting."""

    def __init__(
        self,
        parent=None,
        *,
        initial_dataset: Any = None,
        initial_path: str | None = None,
        model_type: str | None = None,
        taus=None,
        bounds=None,
        fixed=None,
        scheme=None,
        loaded_joint_fit=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("PyRATE-TA - Joint Multi-Dataset Global & Target Fitting")
        self._entries: list[_DatasetRowEntry] = []
        self._current_row: int = -1
        self._syncing_inspector: bool = False
        self.joint_result: Any = None
        self.custom_scheme = scheme
        self._shared_constraints: list[Any] = []
        self._shared_share_warp: bool = False
        self._shared_apply_warp_to_gs: bool = True
        self._last_dir: str | None = getattr(parent, "_last_dir", None)
        self._dark = self._is_dark_theme()

        self._resize_to_screen()
        self._build_ui()
        self._wire_signals()

        s = pr.get_settings()
        init_mt = str(model_type or s.model_type)
        self._select_model_type(init_mt)
        if scheme is not None:
            self._update_scheme_label()
        self._populate_taus_table(taus=taus, bounds=bounds, fixed=fixed)
        self._sync_mode_b_controls()
        self._sync_inspector_from_row(-1)

        if loaded_joint_fit is not None:
            self.load_joint_result(loaded_joint_fit)
        elif initial_dataset is not None:
            self.add_dataset(initial_dataset, path=initial_path)

    @staticmethod
    def _is_dark_theme() -> bool:
        try:
            from pymorgan.gui.theme import is_dark_palette

            return bool(is_dark_palette())
        except Exception:
            return False

    def _resize_to_screen(self):
        screen = self.screen() or QApplication.primaryScreen()
        w, h = 1360, 850
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(w, avail.width() - 40)
            h = min(h, avail.height() - 40)
        self.resize(max(960, w), max(640, h))

    def _btn_style(self, btn: QPushButton, palette: str, font_size: str = "11px"):
        btn.setStyleSheet(
            button_stylesheet(
                palette,
                self._dark,
                font_size=font_size,
                checkable=btn.isCheckable(),
            )
        )

    # ------------------------------------------------------------------ #
    #                            UI Layout                               #
    # ------------------------------------------------------------------ #
    def _build_ui(self):
        from pymorgan.gui.widgetplot import WidgetPlot

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, stretch=1)

        # --- Left pane: datasets + inspector + shared model ------------- #
        left_scroll = QScrollArea(splitter)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_scroll.setMinimumWidth(400)
        left = QWidget(left_scroll)
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 4, 0)
        left_lay.setSpacing(6)

        # 1. Datasets group (5-col list + Selected-Dataset Inspector)
        ds_group = QGroupBox("Datasets && Per-Dataset Setup", left)
        ds_lay = QVBoxLayout(ds_group)
        ds_lay.setSpacing(6)

        ds_bar = QHBoxLayout()
        ds_bar.setSpacing(5)
        self.AddDatasetBtn = QPushButton("Add Dataset(s)...", ds_group)
        self.AddMainDatasetBtn = QPushButton("+ Main Window Data", ds_group)
        self.SplitChannelsBtn = QPushButton("Split Multi-Channel File", ds_group)
        self.ExpandDetectorsBtn = self.SplitChannelsBtn  # backwards-compatible alias
        self.RemoveDatasetBtn = QPushButton("Remove", ds_group)
        self.ClearDatasetsBtn = QPushButton("Clear All", ds_group)
        for btn, pal in (
            (self.AddDatasetBtn, "load"),
            (self.AddMainDatasetBtn, "neutral"),
            (self.SplitChannelsBtn, "neutral"),
            (self.RemoveDatasetBtn, "remove"),
            (self.ClearDatasetsBtn, "clear"),
        ):
            self._btn_style(btn, pal)
            ds_bar.addWidget(btn)
        ds_bar.addStretch()
        self.SplitChannelsBtn.setVisible(False)
        self.SplitChannelsBtn.setToolTip(
            "Split a multi-detector .pdat array Z(delay, probe, detector) into separate rows per channel"
        )
        has_parent_ds = getattr(self.parent(), "dataset", None) is not None
        self.AddMainDatasetBtn.setEnabled(bool(has_parent_ds))
        ds_lay.addLayout(ds_bar)

        self.datasets_table = QTableWidget(0, 5, ds_group)
        self.datasets_table.setHorizontalHeaderLabels(
            ["#", "Dataset", "Grid & Units", "Window / t_min", "Status"]
        )
        self.datasets_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.datasets_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.datasets_table.verticalHeader().setVisible(False)
        self.datasets_table.verticalHeader().setDefaultSectionSize(24)
        hdr = self.datasets_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(COL_LIST_LABEL, QHeaderView.ResizeMode.Stretch)
        self.datasets_table.setColumnWidth(COL_LIST_IDX, 28)
        self.datasets_table.setColumnWidth(COL_LIST_GRID, 150)
        self.datasets_table.setColumnWidth(COL_LIST_WINDOW, 132)
        self.datasets_table.setColumnWidth(COL_LIST_STATUS, 155)
        self.datasets_table.setMinimumHeight(88)
        self.datasets_table.setMaximumHeight(136)
        ds_lay.addWidget(self.datasets_table)

        # Selected-Dataset Inspector Card
        self.inspector_group = QGroupBox("Selected Dataset", ds_group)
        ins_lay = QVBoxLayout(self.inspector_group)
        ins_lay.setSpacing(5)

        self.pfid_banner = QLabel(self.inspector_group)
        self.pfid_banner.setWordWrap(True)
        self.pfid_banner.setStyleSheet(
            "background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; "
            "border-radius: 4px; padding: 4px 8px; font-size: 11px; font-weight: 600;"
        )
        self.pfid_banner.setVisible(False)
        ins_lay.addWidget(self.pfid_banner)

        igrid = QGridLayout()
        igrid.setHorizontalSpacing(8)
        igrid.setVerticalSpacing(4)

        self.ins_label = QLineEdit(self.inspector_group)
        self.ins_label.setMinimumWidth(40)
        self.ins_detector = QComboBox(self.inspector_group)
        _compact_combo(self.ins_detector, 10)
        self.ins_weight_scale = QLineEdit(self.inspector_group)
        self.ins_weight_scale.setMinimumWidth(40)
        self.ins_weight_scale.setPlaceholderText("1.0")

        igrid.addWidget(QLabel("Label:", self.inspector_group), 0, 0)
        igrid.addWidget(self.ins_label, 0, 1)
        igrid.addWidget(QLabel("Channel:", self.inspector_group), 0, 2)
        igrid.addWidget(self.ins_detector, 0, 3)
        igrid.addWidget(QLabel("Wt scale:", self.inspector_group), 0, 4)
        igrid.addWidget(self.ins_weight_scale, 0, 5)

        self.lbl_delay_range = QLabel("Delay range:", self.inspector_group)
        self.ins_delay_range = QLineEdit(self.inspector_group)
        self.ins_delay_range.setMinimumWidth(40)
        self.ins_delay_range.setPlaceholderText("full")
        self.lbl_probe_range = QLabel("Probe range:", self.inspector_group)
        self.ins_probe_range = QLineEdit(self.inspector_group)
        self.ins_probe_range.setMinimumWidth(40)
        self.ins_probe_range.setPlaceholderText("full")
        self.lbl_tmin = QLabel("t_min:", self.inspector_group)
        self.ins_tmin = QLineEdit(self.inspector_group)
        self.ins_tmin.setMinimumWidth(40)
        self.ins_tmin.setPlaceholderText("None")
        self.ins_tmin.setToolTip(
            "Early-delay clip threshold in this dataset's time unit (excludes delays t < t_min)"
        )

        igrid.addWidget(self.lbl_delay_range, 1, 0)
        igrid.addWidget(self.ins_delay_range, 1, 1)
        igrid.addWidget(self.lbl_probe_range, 1, 2)
        igrid.addWidget(self.ins_probe_range, 1, 3)
        igrid.addWidget(self.lbl_tmin, 1, 4)
        igrid.addWidget(self.ins_tmin, 1, 5)

        t0_box = QHBoxLayout()
        t0_box.setSpacing(4)
        self.lbl_t0 = QLabel("t0:", self.inspector_group)
        self.ins_t0 = QLineEdit(self.inspector_group)
        self.ins_t0.setMinimumWidth(40)
        self.ins_fix_t0 = QCheckBox("Fix", self.inspector_group)
        t0_box.addWidget(self.ins_t0)
        t0_box.addWidget(self.ins_fix_t0)

        irf_box = QHBoxLayout()
        irf_box.setSpacing(4)
        self.lbl_irf = QLabel("IRF FWHM:", self.inspector_group)
        self.ins_irf = QLineEdit(self.inspector_group)
        self.ins_irf.setMinimumWidth(40)
        self.ins_irf.setPlaceholderText("None")
        self.ins_fix_irf = QCheckBox("Fix", self.inspector_group)
        irf_box.addWidget(self.ins_irf)
        irf_box.addWidget(self.ins_fix_irf)

        self.ins_artifact = QCheckBox("Coherent artefact", self.inspector_group)
        igrid.addWidget(self.lbl_t0, 2, 0)
        igrid.addLayout(t0_box, 2, 1)
        igrid.addWidget(self.lbl_irf, 2, 2)
        igrid.addLayout(irf_box, 2, 3)
        igrid.addWidget(self.ins_artifact, 2, 4, 1, 2)

        self.ins_c0 = QLineEdit(self.inspector_group)
        self.ins_c0.setMinimumWidth(40)
        self.ins_c0.setPlaceholderText("default")
        eta_box = QHBoxLayout()
        eta_box.setSpacing(4)
        self.ins_eta = QLineEdit(self.inspector_group)
        self.ins_eta.setMinimumWidth(40)
        self.ins_fix_eta = QCheckBox("Fix", self.inspector_group)
        eta_box.addWidget(self.ins_eta)
        eta_box.addWidget(self.ins_fix_eta)

        gs_box = QHBoxLayout()
        gs_box.setSpacing(4)
        self.ins_gs_label = QLabel("None", self.inspector_group)
        self.ins_gs_label.setMinimumWidth(40)
        self.ins_gs_label.setStyleSheet("color: #475569; font-size: 11px;")
        self.AttachGSBtn = QPushButton("GS Ref...", self.inspector_group)
        self.ClearGSBtn = QPushButton("×", self.inspector_group)
        self.ClearGSBtn.setFixedWidth(24)
        self.ClearGSBtn.setToolTip("Clear attached ground-state reference spectrum")
        self._btn_style(self.AttachGSBtn, "ss_abs", font_size="10px")
        self._btn_style(self.ClearGSBtn, "remove", font_size="10px")
        gs_box.addWidget(self.ins_gs_label, stretch=1)
        gs_box.addWidget(self.AttachGSBtn)
        gs_box.addWidget(self.ClearGSBtn)

        igrid.addWidget(QLabel("Initial c0:", self.inspector_group), 3, 0)
        igrid.addWidget(self.ins_c0, 3, 1)
        igrid.addWidget(QLabel("Scale eta:", self.inspector_group), 3, 2)
        igrid.addLayout(eta_box, 3, 3)
        igrid.addWidget(QLabel("GS Ref:", self.inspector_group), 3, 4)
        igrid.addLayout(gs_box, 3, 5)

        sc_box = QHBoxLayout()
        sc_box.setSpacing(4)
        self.ins_constraints_label = QLabel("None", self.inspector_group)
        self.ins_constraints_label.setStyleSheet("color: #475569; font-size: 11px;")
        self.InsConstraintsBtn = QPushButton("Constraints...", self.inspector_group)
        self._btn_style(self.InsConstraintsBtn, "neutral", font_size="10px")
        sc_box.addWidget(self.ins_constraints_label, stretch=1)
        sc_box.addWidget(self.InsConstraintsBtn)
        igrid.addWidget(QLabel("Spectra:", self.inspector_group), 4, 0)
        igrid.addLayout(sc_box, 4, 1, 1, 5)

        ins_lay.addLayout(igrid)
        ds_lay.addWidget(self.inspector_group)
        left_lay.addWidget(ds_group)

        # 2. Shared model & weighting group
        mod_group = QGroupBox("Shared Model && Weighting", left)
        mod_grid = QGridLayout(mod_group)
        mod_grid.setSpacing(5)

        family_row = QHBoxLayout()
        self.JointParallelBtn = QPushButton("Parallel", mod_group)
        self.JointSequentialBtn = QPushButton("Sequential", mod_group)
        self.JointTargetBtn = QPushButton("Target", mod_group)
        self._model_group = QButtonGroup(self)
        self._model_group.setExclusive(True)
        for btn, pal in (
            (self.JointParallelBtn, "model_parallel"),
            (self.JointSequentialBtn, "model_sequential"),
            (self.JointTargetBtn, "model_target"),
        ):
            btn.setCheckable(True)
            self._model_group.addButton(btn)
            self._btn_style(btn, pal)
            family_row.addWidget(btn)
        self.DefineSchemeBtn = QPushButton("Define Scheme...", mod_group)
        self._btn_style(self.DefineSchemeBtn, "neutral")
        family_row.addWidget(self.DefineSchemeBtn)
        self.scheme_label = QLabel("No target scheme", mod_group)
        self.scheme_label.setMinimumWidth(40)
        self.scheme_label.setStyleSheet("color: #64748b;")
        family_row.addWidget(self.scheme_label, stretch=1)
        mod_grid.addLayout(family_row, 0, 0, 1, 2)

        mod_grid.addWidget(QLabel("Spectra coupling:", mod_group), 1, 0)
        self.spectra_mode_combo = QComboBox(mod_group)
        self.spectra_mode_combo.addItem(
            "Independent spectra per dataset",
            userData="independent",
        )
        self.spectra_mode_combo.addItem(
            "Shared species spectra (common probe axis)",
            userData="shared",
        )
        self.spectra_mode_combo.setToolTip(
            "Independent spectra: each dataset solves its own species spectra on its own probe axis while sharing the kinetic model.\n"
            "Shared spectra: all datasets share a common probe axis and species spectra matrix, scaled per dataset by eta."
        )
        _compact_combo(self.spectra_mode_combo, 18)
        mod_grid.addWidget(self.spectra_mode_combo, 1, 1)

        mod_grid.addWidget(QLabel("Probe alignment:", mod_group), 2, 0)
        self.align_probes_combo = QComboBox(mod_group)
        self.align_probes_combo.addItem("Identical probe grids", userData="strict")
        self.align_probes_combo.addItem("Interpolate overlapping range", userData="interpolate")
        self.align_probes_combo.setToolTip(
            "How probe axes are matched when 'Shared species spectra' is selected"
        )
        _compact_combo(self.align_probes_combo, 14)
        mod_grid.addWidget(self.align_probes_combo, 2, 1)

        irf_share_row = QHBoxLayout()
        irf_share_row.addWidget(QLabel("t0 mode:", mod_group))
        self.t0_sharing_combo = QComboBox(mod_group)
        self.t0_sharing_combo.addItem("Per-dataset", userData="per_dataset")
        self.t0_sharing_combo.addItem("Shared single t0", userData="shared")
        _compact_combo(self.t0_sharing_combo, 10)
        irf_share_row.addWidget(self.t0_sharing_combo)
        irf_share_row.addWidget(QLabel("IRF mode:", mod_group))
        self.irf_sharing_combo = QComboBox(mod_group)
        self.irf_sharing_combo.addItem("Per-dataset", userData="per_dataset")
        self.irf_sharing_combo.addItem("Shared single IRF", userData="shared")
        _compact_combo(self.irf_sharing_combo, 10)
        irf_share_row.addWidget(self.irf_sharing_combo)
        mod_grid.addLayout(irf_share_row, 3, 0, 1, 2)

        self.use_weights_chk = QCheckBox("Noise weights (reduced chi2)", mod_group)
        self.use_weights_chk.setChecked(bool(pr.get_settings().use_noise_weights))
        self.equalize_blocks_chk = QCheckBox(
            "Equalize dataset pixel counts", mod_group
        )
        self.equalize_blocks_chk.setChecked(True)
        mod_grid.addWidget(self.use_weights_chk, 4, 0)
        mod_grid.addWidget(self.equalize_blocks_chk, 4, 1)

        bal_row = QHBoxLayout()
        bal_row.addWidget(QLabel("Balancing:", mod_group))
        self.balance_combo = QComboBox(mod_group)
        self.balance_combo.addItem("Auto (MAD/SVD noise floor)", userData="auto")
        self.balance_combo.addItem("RMS amplitude", userData="rms")
        self.balance_combo.addItem("Unbalanced", userData="none")
        _compact_combo(self.balance_combo, 12)
        bal_row.addWidget(self.balance_combo)
        bal_row.addWidget(QLabel("Solver:", mod_group))
        self.method_combo = QComboBox(mod_group)
        for lbl, m in FIT_METHODS.items():
            self.method_combo.addItem(lbl, userData=m)
        _compact_combo(self.method_combo, 12)
        bal_row.addWidget(self.method_combo)
        mod_grid.addLayout(bal_row, 5, 0, 1, 2)
        left_lay.addWidget(mod_group)

        # 3. Shared lifetimes / rates group
        tau_group = QGroupBox("Shared Lifetimes / Rates", left)
        tau_lay = QVBoxLayout(tau_group)
        tau_bar = QHBoxLayout()
        self.AddTauBtn = QPushButton("+ Add", tau_group)
        self.RemoveTauBtn = QPushButton("- Remove", tau_group)
        self.SpectralConstraintsBtn = QPushButton("Spectral Constraints...", tau_group)
        self.SpectralConstraintsBtn.setToolTip(
            "Pin species to known reference spectra, fit probe-axis calibration shifts/warps, "
            "or apply sign and zero-absorption windows"
        )
        self._btn_style(self.AddTauBtn, "add")
        self._btn_style(self.RemoveTauBtn, "remove")
        self._btn_style(self.SpectralConstraintsBtn, "neutral")
        tau_bar.addWidget(self.AddTauBtn)
        tau_bar.addWidget(self.RemoveTauBtn)
        tau_bar.addWidget(self.SpectralConstraintsBtn)
        tau_bar.addStretch()
        tau_lay.addLayout(tau_bar)

        self.taus_table = QTableWidget(0, 6, tau_group)
        self.taus_table.setHorizontalHeaderLabels(["Param", "Value", "1σ Err", "LB", "UB", "Fix?"])
        self.taus_table.verticalHeader().setVisible(False)
        self.taus_table.verticalHeader().setDefaultSectionSize(22)
        thdr = self.taus_table.horizontalHeader()
        thdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for c, w in ((COL_TAU_PARAM, 74), (COL_TAU_LB, 58), (COL_TAU_UB, 58), (COL_TAU_FIX, 42)):
            thdr.setSectionResizeMode(c, QHeaderView.ResizeMode.Fixed)
            self.taus_table.setColumnWidth(c, w)
        self.taus_table.setMinimumHeight(110)
        self.taus_table.setMaximumHeight(160)
        tau_lay.addWidget(self.taus_table)

        act_row = QHBoxLayout()
        self.PreviewJointBtn = QPushButton("Preview", tau_group)
        self.RunJointFitBtn = QPushButton("FIT JOINT DATA", tau_group)
        self._btn_style(self.PreviewJointBtn, "preview")
        self._btn_style(self.RunJointFitBtn, "fit", font_size="13px")
        self.RunJointFitBtn.setMinimumHeight(32)
        act_row.addWidget(self.PreviewJointBtn, stretch=1)
        act_row.addWidget(self.RunJointFitBtn, stretch=2)
        tau_lay.addLayout(act_row)
        left_lay.addWidget(tau_group, stretch=1)
        left_scroll.setWidget(left)

        # --- Right pane: visualisation, report & exports ---------------- #
        right = QWidget(splitter)
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(4, 0, 0, 0)
        right_lay.setSpacing(6)

        self.status_banner = QLabel(
            "Add one or more datasets (or open a .prfit joint session) to start.", right
        )
        self.status_banner.setWordWrap(True)
        self.status_banner.setStyleSheet("font-weight: bold;")
        right_lay.addWidget(self.status_banner)

        view_top = QHBoxLayout()
        view_top.setSpacing(6)
        view_top.addWidget(QLabel("Inspect:", right))
        self.view_dataset_combo = QComboBox(right)
        _compact_combo(self.view_dataset_combo, 5)
        view_top.addWidget(self.view_dataset_combo, stretch=1)
        self.all_spectra_layout_combo = QComboBox(right)
        self.all_spectra_layout_combo.addItem("Side-by-side (1×M)", userData="horizontal")
        self.all_spectra_layout_combo.addItem("Stacked (M×1)", userData="vertical")
        self.all_spectra_layout_combo.addItem("Grid", userData="grid")
        _compact_combo(self.all_spectra_layout_combo, 5)
        self.all_spectra_layout_combo.setToolTip(
            "Subplot arrangement when 'All Spectra' is active"
        )
        view_top.addWidget(self.all_spectra_layout_combo)
        self.share_y_chk = QCheckBox("Share Y", right)
        self.share_y_chk.setToolTip(
            "Share the vertical amplitude axis across 'All Spectra' panels"
        )
        view_top.addWidget(self.share_y_chk)
        self.recover_gsb_chk = QCheckBox("Recover GSB", right)
        view_top.addWidget(self.recover_gsb_chk)
        self.PopOutPlotBtn = QPushButton("Pop Out", right)
        self._btn_style(self.PopOutPlotBtn, "neutral")
        self.PopOutPlotBtn.setEnabled(False)
        view_top.addWidget(self.PopOutPlotBtn)
        right_lay.addLayout(view_top)

        view_tabs = QHBoxLayout()
        view_tabs.setSpacing(4)
        self.ViewAllSpectraBtn = QPushButton("All Spectra", right)
        self.ViewSpectraBtn = QPushButton("Spectra", right)
        self.ViewConcBtn = QPushButton("Concentrations", right)
        self.ViewTrioBtn = QPushButton("Data / Fit / Resid.", right)
        self.ViewReportBtn = QPushButton("Report", right)
        self._view_group = QButtonGroup(self)
        self._view_group.setExclusive(True)
        for btn in (
            self.ViewAllSpectraBtn,
            self.ViewSpectraBtn,
            self.ViewConcBtn,
            self.ViewTrioBtn,
            self.ViewReportBtn,
        ):
            btn.setCheckable(True)
            self._view_group.addButton(btn)
            self._btn_style(btn, "fit")
            view_tabs.addWidget(btn)
        self.ViewSpectraBtn.setChecked(True)
        view_tabs.addStretch()
        right_lay.addLayout(view_tabs)

        self.view_stack = QStackedWidget(right)
        self.plot_area = WidgetPlot(self.view_stack)
        self.report_box = QPlainTextEdit(self.view_stack)
        self.report_box.setReadOnly(True)
        self.report_box.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = self.report_box.font()
        font.setFamily("Consolas" if os.name == "nt" else "Monospace")
        self.report_box.setFont(font)
        self.view_stack.addWidget(self.plot_area)
        self.view_stack.addWidget(self.report_box)
        right_lay.addWidget(self.view_stack, stretch=1)

        io_row1 = QHBoxLayout()
        io_row1.setSpacing(5)
        io_row2 = QHBoxLayout()
        io_row2.setSpacing(5)
        self.OpenJointSessionBtn = QPushButton("Open .prfit...", right)
        self.SaveJointSessionBtn = QPushButton("Save .prfit...", right)
        self.ExportJointSpectraBtn = QPushButton("Export Spectra...", right)
        self.ExportJointSpectraBtn.setToolTip(
            "Export DAS/EAS/SAS spectra across all datasets as a combined side-by-side CSV, separate CSVs, or .zip"
        )
        self.ExportJointResultsBtn = QPushButton("Export Results...", right)
        self.ExportJointScriptBtn = QPushButton("Export .py...", right)
        self.CopyJointScriptBtn = QPushButton("Copy .py", right)
        self.SendToMainBtn = QPushButton("Load Selected in Main Window", right)
        self.CloseBtn = QPushButton("Close", right)
        for btn, pal in (
            (self.OpenJointSessionBtn, "load"),
            (self.SaveJointSessionBtn, "io_save"),
            (self.ExportJointSpectraBtn, "io_save"),
            (self.ExportJointResultsBtn, "io_save"),
            (self.ExportJointScriptBtn, "neutral"),
            (self.CopyJointScriptBtn, "neutral"),
            (self.SendToMainBtn, "fit"),
            (self.CloseBtn, "clear"),
        ):
            self._btn_style(btn, pal)
        for btn in (
            self.OpenJointSessionBtn,
            self.SaveJointSessionBtn,
            self.ExportJointSpectraBtn,
            self.ExportJointResultsBtn,
        ):
            io_row1.addWidget(btn)
        io_row1.addStretch()
        io_row2.addWidget(self.ExportJointScriptBtn)
        io_row2.addWidget(self.CopyJointScriptBtn)
        io_row2.addStretch()
        io_row2.addWidget(self.SendToMainBtn)
        io_row2.addWidget(self.CloseBtn)
        right_lay.addLayout(io_row1)
        right_lay.addLayout(io_row2)

        self._post_fit_buttons = (
            self.SaveJointSessionBtn,
            self.ExportJointSpectraBtn,
            self.ExportJointResultsBtn,
            self.ExportJointScriptBtn,
            self.CopyJointScriptBtn,
            self.SendToMainBtn,
            self.PopOutPlotBtn,
        )
        for btn in self._post_fit_buttons:
            btn.setEnabled(False)
        self._sync_view_controls()

        splitter.setStretchFactor(0, 11)
        splitter.setStretchFactor(1, 13)
        splitter.setSizes([600, 740])

    def _wire_signals(self):
        self.AddDatasetBtn.clicked.connect(self.add_datasets_dialog)
        self.AddMainDatasetBtn.clicked.connect(self.add_main_window_dataset)
        self.SplitChannelsBtn.clicked.connect(self.expand_detectors)
        self.RemoveDatasetBtn.clicked.connect(self.remove_selected_dataset)
        self.ClearDatasetsBtn.clicked.connect(self.clear_datasets)
        self.datasets_table.currentCellChanged.connect(
            lambda r, *_: self._sync_inspector_from_row(r)
        )

        # Inspector edits -> entry state
        for w in (
            self.ins_label,
            self.ins_delay_range,
            self.ins_probe_range,
            self.ins_tmin,
            self.ins_t0,
            self.ins_irf,
            self.ins_c0,
            self.ins_eta,
            self.ins_weight_scale,
        ):
            w.editingFinished.connect(self._commit_inspector_to_row)
        self.ins_detector.currentIndexChanged.connect(lambda *_: self._commit_inspector_to_row())
        for chk in (
            self.ins_fix_t0,
            self.ins_fix_irf,
            self.ins_artifact,
            self.ins_fix_eta,
        ):
            chk.toggled.connect(lambda *_: self._commit_inspector_to_row())
        self.AttachGSBtn.clicked.connect(lambda: self.attach_gs_reference())
        self.ClearGSBtn.clicked.connect(lambda: self.clear_gs_reference())
        self.InsConstraintsBtn.clicked.connect(
            lambda: self.open_spectral_constraints_dialog(dataset_index=self._current_row)
        )
        self.SpectralConstraintsBtn.clicked.connect(lambda: self.open_spectral_constraints_dialog())

        self._model_group.buttonToggled.connect(lambda _b, c: c and self._on_model_changed())
        self.DefineSchemeBtn.clicked.connect(self.define_scheme_dialog)
        self.spectra_mode_combo.currentIndexChanged.connect(lambda *_: self._sync_mode_b_controls())
        self.use_weights_chk.toggled.connect(self._on_use_weights_toggled)

        self.AddTauBtn.clicked.connect(self._add_tau_row)
        self.RemoveTauBtn.clicked.connect(self._remove_tau_row)
        self.PreviewJointBtn.clicked.connect(lambda: self.run_joint_fit(preview=True))
        self.RunJointFitBtn.clicked.connect(lambda: self.run_joint_fit(preview=False))

        self.view_dataset_combo.currentIndexChanged.connect(lambda *_: self.render_current_view())
        self.all_spectra_layout_combo.currentIndexChanged.connect(lambda *_: self.render_current_view())
        self.share_y_chk.toggled.connect(lambda *_: self.render_current_view())
        self._view_group.buttonToggled.connect(lambda _b, c: c and self._on_view_mode_changed())
        self.recover_gsb_chk.toggled.connect(lambda *_: self.render_current_view())
        self.PopOutPlotBtn.clicked.connect(self.popout_current_view)

        self.OpenJointSessionBtn.clicked.connect(lambda: self.open_joint_session_dialog())
        self.SaveJointSessionBtn.clicked.connect(lambda: self.save_joint_session_dialog())
        self.ExportJointSpectraBtn.clicked.connect(lambda: self.export_joint_spectra_dialog())
        self.ExportJointResultsBtn.clicked.connect(lambda: self.export_joint_results_dialog())
        self.ExportJointScriptBtn.clicked.connect(lambda: self.export_joint_script_dialog())
        self.CopyJointScriptBtn.clicked.connect(self.copy_joint_script)
        self.SendToMainBtn.clicked.connect(self.send_selected_to_main_window)
        self.CloseBtn.clicked.connect(self.close)

    def closeEvent(self, event):
        try:
            self.plot_area.figure.clear()
        except Exception:
            pass
        super().closeEvent(event)

    # ------------------------------------------------------------------ #
    #                  Dataset List & Inspector Management               #
    # ------------------------------------------------------------------ #
    def _dialog_dir(self) -> str:
        if self._last_dir and Path(self._last_dir).is_dir():
            return self._last_dir
        par = self.parent()
        if par is not None and hasattr(par, "_get_dialog_dir"):
            return par._get_dialog_dir()
        return str(Path.home())

    def add_datasets_dialog(self):
        """Open file picker allowing multi-selection of transient datasets."""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Transient Dataset(s)",
            self._dialog_dir(),
            "Processed 1D transient (*.pdat);;All files (*)",
        )
        if not paths:
            return
        self._last_dir = str(Path(paths[0]).parent)
        for p in paths:
            try:
                ds = pm.load_1D(p, data_type="PDAT")
                self.add_dataset(ds, path=p)
            except Exception as exc:
                logger.debug("loading dataset %s failed", p, exc_info=True)
                QMessageBox.warning(self, "Load dataset failed", f"{Path(p).name}:\n{exc}")

    def add_main_window_dataset(self):
        """Import the dataset (and any steady-state reference spectra) currently open in MainWindow."""
        par = self.parent()
        ds = getattr(par, "dataset", None) if par is not None else None
        if ds is None:
            QMessageBox.information(self, "No dataset", "No dataset is loaded in the main window.")
            return
        gs_spec = getattr(ds, "gs_spectrum", None)
        gs_path = getattr(ds, "gs_path", None)
        em_spec = getattr(ds, "em_spectrum", None)
        em_path = getattr(ds, "em_path", None)
        if gs_spec is None and par is not None and getattr(par, "_ss_abs", None) is not None:
            try:
                from ..io.reference import interpolate_reference_spectrum

                ss = par._ss_abs
                gs_spec = interpolate_reference_spectrum(ss["X"], ss["Y"], np.asarray(ds.probe, float))
                gs_path = ss.get("filename") or "main_window_gs"
            except Exception:
                pass
        self.add_dataset(
            ds,
            path=getattr(par, "_current_path", None),
            gs_spectrum=gs_spec,
            gs_path=gs_path,
            em_spectrum=em_spec,
            em_path=em_path,
        )

    def add_dataset(
        self,
        dataset: Any,
        *,
        path: str | None = None,
        label: str | None = None,
        detector: int = 0,
        delay_range=None,
        probe_range=None,
        t_min: float | None = None,
        t0: float = 0.0,
        fix_t0: bool = True,
        irf_fwhm: float | None = None,
        fix_irf: bool = True,
        coherent_artifact: bool = False,
        c0=None,
        eta: float | None = None,
        fix_eta: bool | None = None,
        weight_scale: float = 1.0,
        gs_spectrum=None,
        gs_path: str | None = None,
        em_spectrum=None,
        em_path: str | None = None,
        info_override: str | None = None,
        time_unit: str | None = None,
        probe_unit: str | None = None,
        probe_label: str | None = None,
        signal_unit: str | None = None,
    ) -> int:
        """Append one dataset entry and sync both the 5-col table and the Inspector."""
        row = len(self._entries)
        src = path or getattr(dataset, "source", None)
        if label:
            lbl = str(label)
        elif src:
            lbl = Path(str(src)).stem
        else:
            lbl = f"dataset_{row + 1}"

        n_det = 1
        tu = time_unit or "ps"
        pu = probe_unit or ""
        pl = probe_label or ""
        su = signal_unit or "mOD"
        if dataset is not None:
            Z = np.asarray(dataset.Z)
            n_det = int(Z.shape[2]) if Z.ndim == 3 else 1
            units = getattr(dataset, "units", {}) or {}
            tu = str(units.get("unitsT_ltx") or tu)
            pu = str(units.get("unitsL_ltx") or pu)
            pl = str(units.get("unitsL_lbl") or pl)
            su = str(units.get("unitsZ_ltx") or su)
            if gs_spectrum is None and getattr(dataset, "gs_spectrum", None) is not None:
                gs_spectrum = getattr(dataset, "gs_spectrum", None)
                gs_path = getattr(dataset, "gs_path", None) or getattr(dataset, "gs_filename", None)
            if em_spectrum is None and getattr(dataset, "em_spectrum", None) is not None:
                em_spectrum = getattr(dataset, "em_spectrum", None)
                em_path = getattr(dataset, "em_path", None) or getattr(dataset, "em_filename", None)

        if irf_fwhm is None:
            s_irf = pr.get_settings().irf_fwhm
            irf_str = "" if s_irf is None else f"{float(s_irf):g}"
        else:
            irf_str = f"{float(irf_fwhm):g}"

        dr_str = _format_range_tuple(delay_range)
        pr_str = _format_range_tuple(probe_range)
        tmin_str = "" if t_min is None else f"{float(t_min):g}"
        c0_str = "" if c0 is None else ", ".join(f"{float(v):g}" for v in np.atleast_1d(c0))
        if fix_eta is None:
            fix_eta = row == 0
        eta_str = ("1.0" if row == 0 else "auto") if eta is None else f"{float(eta):g}"

        entry = _DatasetRowEntry(
            dataset=dataset,
            path=None if src is None else str(src),
            label=lbl,
            detector=int(detector),
            n_detectors=n_det,
            delay_range_text=dr_str,
            probe_range_text=pr_str,
            t_min_text=tmin_str,
            t0=float(t0),
            fix_t0=bool(fix_t0),
            irf_text=irf_str,
            fix_irf=bool(fix_irf),
            coherent_artifact=bool(coherent_artifact),
            c0_text=c0_str,
            eta_text=eta_str,
            fix_eta=bool(fix_eta),
            weight_scale_text=f"{float(weight_scale):g}",
            gs_spectrum=None if gs_spectrum is None else np.asarray(gs_spectrum, dtype=float),
            gs_path=None if gs_path is None else str(gs_path),
            em_spectrum=None if em_spectrum is None else np.asarray(em_spectrum, dtype=float),
            em_path=None if em_path is None else str(em_path),
            time_unit=tu,
            probe_unit=pu,
            probe_label=pl,
            signal_unit=su,
            info_override=info_override,
        )
        self._entries.append(entry)
        self.datasets_table.blockSignals(True)
        self.datasets_table.insertRow(row)
        self._refresh_dataset_row(row)
        self.datasets_table.blockSignals(False)
        self._update_split_channels_visibility()

        self.datasets_table.selectRow(row)
        self._sync_inspector_from_row(row)
        self._sync_constraints_ui()
        return row

    def _entry_grid_summary(self, entry: _DatasetRowEntry) -> str:
        tu = _format_unit_display(entry.time_unit) or "ps"
        pu = _format_unit_display(entry.probe_unit) or "probe"
        if entry.dataset is not None:
            Z = np.asarray(entry.dataset.Z)
            n_t = int(Z.shape[0])
            n_p = int(Z.shape[1]) if Z.ndim >= 2 else 1
            has_noise = False
            try:
                has_noise = entry.dataset.noise_array() is not None
            except Exception:
                pass
            parts = [tu, pu]
            if entry.n_detectors > 1:
                parts.append(f"ch {entry.detector}/{entry.n_detectors}")
            if has_noise:
                parts.append("σ")
            return f"{n_t}×{n_p} ({', '.join(parts)})"
        return entry.info_override or f"offline ({tu}, {pu})"

    def _refresh_dataset_row(self, row: int) -> None:
        if not (0 <= row < len(self._entries)):
            return
        entry = self._entries[row]
        tu = _format_unit_display(entry.time_unit) or "ps"
        win = entry.delay_range_text.strip() or "full"
        if entry.t_min_text.strip():
            win = f"{win} | t≥{entry.t_min_text.strip()}"

        status_parts: list[str] = []
        if _is_rising_edge_clipped(entry):
            status_parts.append("edge [fixed]")
        else:
            status_parts.append(f"t0={entry.t0:g}{'' if entry.fix_t0 else ' (free)'}")
        if entry.gs_spectrum is not None:
            gs_name = Path(entry.gs_path).stem if entry.gs_path else "GS"
            status_parts.append(f"GS:{gs_name}")
        if self._spectra_mode() == "independent" and entry.spectral_constraints:
            from .spectral_constraints_dialog import count_active_constraints

            n_sc = count_active_constraints(entry.spectral_constraints)
            if n_sc > 0:
                status_parts.append(f"SC:{n_sc}")
        if self._spectra_mode() == "shared":
            status_parts.append(f"η={entry.eta_text}{'*' if not entry.fix_eta else ''}")

        self.datasets_table.setItem(row, COL_LIST_IDX, _ro_item(f"{row + 1}", align_center=True))
        self.datasets_table.setItem(row, COL_LIST_LABEL, _ro_item(entry.label))
        self.datasets_table.setItem(row, COL_LIST_GRID, _ro_item(self._entry_grid_summary(entry)))
        self.datasets_table.setItem(row, COL_LIST_WINDOW, _ro_item(win))
        self.datasets_table.setItem(row, COL_LIST_STATUS, _ro_item(f"{' | '.join(status_parts)} ({tu})"))

    def _update_split_channels_visibility(self) -> None:
        has_multi = any(e.n_detectors > 1 for e in self._entries)
        self.SplitChannelsBtn.setVisible(bool(has_multi))

    def _sync_inspector_from_row(self, row: int) -> None:
        self._current_row = int(row)
        valid = 0 <= row < len(self._entries)
        self.inspector_group.setEnabled(valid)
        if not valid:
            self.inspector_group.setTitle("Selected Dataset (none)")
            self.pfid_banner.setVisible(False)
            return

        entry = self._entries[row]
        self._syncing_inspector = True
        try:
            tu = _format_unit_display(entry.time_unit) or "ps"
            pu = _format_unit_display(entry.probe_unit) or "native"
            self.inspector_group.setTitle(f"Selected Dataset [{row + 1}/{len(self._entries)}]: {entry.label}")
            self.lbl_delay_range.setText(f"Delay ({tu}):")
            self.lbl_probe_range.setText(f"Probe ({pu}):")
            self.lbl_tmin.setText(f"t_min ({tu}):")
            self.lbl_t0.setText(f"t0 ({tu}):")
            self.lbl_irf.setText(f"IRF ({tu}):")

            self.ins_label.setText(entry.label)
            self.ins_label.setCursorPosition(0)
            self.ins_detector.clear()
            for d in range(max(1, entry.n_detectors)):
                self.ins_detector.addItem(f"Channel {d}" if entry.n_detectors > 1 else "0: Single", userData=d)
            idx_det = max(0, self.ins_detector.findData(int(entry.detector)))
            self.ins_detector.setCurrentIndex(idx_det)
            self.ins_detector.setEnabled(entry.n_detectors > 1)

            self.ins_weight_scale.setText(entry.weight_scale_text)
            self.ins_delay_range.setText(entry.delay_range_text)
            self.ins_delay_range.setCursorPosition(0)
            self.ins_probe_range.setText(entry.probe_range_text)
            self.ins_probe_range.setCursorPosition(0)
            self.ins_tmin.setText(entry.t_min_text)
            self.ins_t0.setText(f"{entry.t0:g}")
            self.ins_fix_t0.setChecked(entry.fix_t0)
            self.ins_irf.setText(entry.irf_text)
            self.ins_fix_irf.setChecked(entry.fix_irf)
            self.ins_artifact.setChecked(entry.coherent_artifact)
            self.ins_c0.setText(entry.c0_text)
            self.ins_eta.setText(entry.eta_text)
            self.ins_fix_eta.setChecked(entry.fix_eta)

            is_shared = self._spectra_mode() == "shared"
            self.ins_eta.setEnabled(is_shared)
            self.ins_fix_eta.setEnabled(is_shared)

            gs_name = Path(entry.gs_path).name if entry.gs_path else ("attached array" if entry.gs_spectrum is not None else "None")
            self.ins_gs_label.setText(gs_name)
            self.ClearGSBtn.setEnabled(entry.gs_spectrum is not None)

            if hasattr(self, "InsConstraintsBtn"):
                from .spectral_constraints_dialog import count_active_constraints

                self.InsConstraintsBtn.setEnabled(not is_shared)
                if is_shared:
                    self.ins_constraints_label.setText("Configured at model level (shared mode)")
                    self.InsConstraintsBtn.setToolTip(
                        "Shared species spectra constraints are configured via Spectral Constraints... below"
                    )
                else:
                    n_row_sc = count_active_constraints(entry.spectral_constraints)
                    self.ins_constraints_label.setText(
                        f"{n_row_sc} active constraint(s)" if n_row_sc else "None"
                    )
                    self.InsConstraintsBtn.setToolTip(
                        "Configure per-species reference spectra, warps, sign & zero windows for this dataset"
                    )

            clipped = _is_rising_edge_clipped(entry)
            if clipped:
                entry.fix_t0 = True
                entry.fix_irf = True
                entry.coherent_artifact = False
                self.ins_fix_t0.setChecked(True)
                self.ins_fix_irf.setChecked(True)
                self.ins_artifact.setChecked(False)
                self.ins_fix_t0.setEnabled(False)
                self.ins_fix_irf.setEnabled(False)
                self.ins_artifact.setEnabled(False)
                self.pfid_banner.setText(
                    f"Rising-edge guard active ({tu}): fitted start excludes t0/IRF — "
                    "t0, IRF FWHM, and Coherent artefact are held fixed."
                )
                self.pfid_banner.setVisible(True)
            else:
                self.ins_fix_t0.setEnabled(True)
                self.ins_fix_irf.setEnabled(True)
                self.ins_artifact.setEnabled(True)
                self.pfid_banner.setVisible(False)
        finally:
            self._syncing_inspector = False

    def _commit_inspector_to_row(self) -> None:
        if self._syncing_inspector or not (0 <= self._current_row < len(self._entries)):
            return
        entry = self._entries[self._current_row]
        entry.label = self.ins_label.text().strip() or f"dataset_{self._current_row + 1}"
        det_val = self.ins_detector.currentData()
        if det_val is not None:
            entry.detector = int(det_val)
        entry.weight_scale_text = self.ins_weight_scale.text().strip() or "1.0"
        entry.delay_range_text = self.ins_delay_range.text().strip()
        entry.probe_range_text = self.ins_probe_range.text().strip()
        entry.t_min_text = self.ins_tmin.text().strip()
        try:
            entry.t0 = float(self.ins_t0.text().strip() or 0.0)
        except ValueError:
            pass
        entry.fix_t0 = bool(self.ins_fix_t0.isChecked())
        entry.irf_text = self.ins_irf.text().strip()
        entry.fix_irf = bool(self.ins_fix_irf.isChecked())
        entry.coherent_artifact = bool(self.ins_artifact.isChecked())
        entry.c0_text = self.ins_c0.text().strip()
        entry.eta_text = self.ins_eta.text().strip() or "auto"
        entry.fix_eta = bool(self.ins_fix_eta.isChecked())

        clipped = _is_rising_edge_clipped(entry)
        if clipped:
            entry.fix_t0 = True
            entry.fix_irf = True
            entry.coherent_artifact = False
        self._sync_inspector_from_row(self._current_row)
        self._refresh_dataset_row(self._current_row)

    def expand_detectors(self):
        """Split any multi-detector Dataset1D row into one row per detector channel."""
        self._commit_inspector_to_row()
        did_expand = False
        new_rows: list[_DatasetRowEntry] = []

        for entry in self._entries:
            if entry.n_detectors > 1:
                did_expand = True
                for det in range(entry.n_detectors):
                    new_rows.append(
                        _DatasetRowEntry(
                            **{
                                **entry.__dict__,
                                "label": f"{entry.label}_ch{det}",
                                "detector": det,
                            }
                        )
                    )
            else:
                new_rows.append(entry)

        if not did_expand:
            self.status_banner.setText("All loaded files are already single-channel.")
            return

        self.clear_datasets()
        self._entries.extend(new_rows)
        self.datasets_table.blockSignals(True)
        self.datasets_table.setRowCount(len(self._entries))
        for r in range(len(self._entries)):
            self._refresh_dataset_row(r)
        self.datasets_table.blockSignals(False)
        self._update_split_channels_visibility()
        self.datasets_table.selectRow(0)
        self._sync_inspector_from_row(0)
        self.status_banner.setText(f"Split multi-channel file into {len(new_rows)} rows.")

    def attach_gs_reference(self, row: int | None = None, path: str | Path | None = None):
        """Load a steady-state absorption reference spectrum for the selected dataset row."""
        if not self._entries:
            QMessageBox.information(self, "No dataset", "Add a dataset before attaching reference spectra.")
            return
        if row is None:
            row = self._current_row if 0 <= self._current_row < len(self._entries) else 0
        if not (0 <= row < len(self._entries)):
            row = 0
        entry = self._entries[row]
        if entry.dataset is None:
            QMessageBox.warning(self, "Dataset offline", "Selected row has no Dataset1D in memory.")
            return

        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Attach Ground-State Absorption Spectrum",
                self._dialog_dir(),
                "Text / Data files (*.txt *.dat *.csv *.tsv *.asc);;All files (*)",
            )
            if not chosen:
                return
            path = chosen
            self._last_dir = str(Path(path).parent)

        try:
            from ..io.reference import interpolate_reference_spectrum, load_reference_spectrum

            x_raw, y_raw = load_reference_spectrum(path)
            probe_ds = np.asarray(entry.dataset.probe, dtype=float)
            gs_grid = interpolate_reference_spectrum(x_raw, y_raw, probe_ds)
            entry.gs_spectrum = gs_grid
            entry.gs_path = str(path)
            entry.dataset.gs_spectrum = gs_grid
            entry.dataset.gs_raw = (x_raw, y_raw)
            entry.dataset.gs_filename = Path(path).name
            entry.dataset.gs_path = str(path)
            self.recover_gsb_chk.setChecked(True)
            if row == self._current_row:
                self._sync_inspector_from_row(row)
            self._refresh_dataset_row(row)
            self.status_banner.setText(f"Attached GS reference {Path(path).name} to row {row + 1}.")
        except Exception as exc:
            QMessageBox.warning(self, "Attach GS reference failed", str(exc))

    def clear_gs_reference(self, row: int | None = None):
        if row is None:
            row = self._current_row
        if not (0 <= row < len(self._entries)):
            return
        entry = self._entries[row]
        entry.gs_spectrum = None
        entry.gs_path = None
        self._sync_inspector_from_row(row)
        self._refresh_dataset_row(row)

    def remove_selected_dataset(self):
        row = self.datasets_table.currentRow()
        if row < 0 and self._current_row >= 0:
            row = self._current_row
        if 0 <= row < len(self._entries):
            self._entries.pop(row)
            self.datasets_table.blockSignals(True)
            self.datasets_table.removeRow(row)
            for r in range(len(self._entries)):
                self._refresh_dataset_row(r)
            self.datasets_table.blockSignals(False)
            self._update_split_channels_visibility()
            next_row = min(row, len(self._entries) - 1)
            if next_row >= 0:
                self.datasets_table.selectRow(next_row)
            self._sync_inspector_from_row(next_row)
            self._sync_constraints_ui()

    def clear_datasets(self):
        self._entries.clear()
        self.datasets_table.blockSignals(True)
        self.datasets_table.setRowCount(0)
        self.datasets_table.blockSignals(False)
        self._update_split_channels_visibility()
        self._sync_inspector_from_row(-1)
        self._sync_constraints_ui()

    # ------------------------------------------------------------------ #
    #                 Model Family, Scheme & Taus Table                  #
    # ------------------------------------------------------------------ #
    def _model_type(self) -> str:
        if self.JointParallelBtn.isChecked():
            return str(pr.ModelType.PARALLEL)
        if self.JointTargetBtn.isChecked():
            return str(pr.ModelType.TARGET)
        return str(pr.ModelType.SEQUENTIAL)

    def _select_model_type(self, model_type: str):
        mapping = {
            str(pr.ModelType.PARALLEL): self.JointParallelBtn,
            str(pr.ModelType.SEQUENTIAL): self.JointSequentialBtn,
            str(pr.ModelType.TARGET): self.JointTargetBtn,
        }
        btn = mapping.get(str(model_type), self.JointSequentialBtn)
        btn.setChecked(True)

    def _spectra_mode(self) -> str:
        return str(self.spectra_mode_combo.currentData() or "independent")

    def _sync_mode_b_controls(self):
        is_shared = self._spectra_mode() == "shared"
        self.align_probes_combo.setEnabled(is_shared)
        self._sync_inspector_from_row(self._current_row)
        for r in range(len(self._entries)):
            self._refresh_dataset_row(r)
        self._sync_constraints_ui()

    def _on_model_changed(self):
        is_target = self._model_type() == str(pr.ModelType.TARGET)
        self.DefineSchemeBtn.setEnabled(is_target)
        self.AddTauBtn.setEnabled(not is_target)
        self.RemoveTauBtn.setEnabled(not is_target)
        self._update_scheme_label()
        if is_target and self.custom_scheme is not None:
            self._sync_taus_table_to_scheme(self.custom_scheme)
        else:
            for r in range(self.taus_table.rowCount()):
                self.taus_table.setItem(r, COL_TAU_PARAM, _ro_item(f"tau{r + 1}"))
        self.recover_gsb_chk.setEnabled(self._model_type() != str(pr.ModelType.PARALLEL))
        self._update_export_spectra_button()
        self._sync_constraints_ui()

    def _update_export_spectra_button(self):
        mt = (
            str(self.joint_result.model_type)
            if self.joint_result is not None
            else self._model_type()
        )
        kind = {"Parallel": "DAS", "Sequential": "EAS", "Target": "SAS"}.get(mt, "Spectra")
        self.ExportJointSpectraBtn.setText(f"Export {kind}...")

    def _sync_view_controls(self):
        is_all = self.ViewAllSpectraBtn.isChecked()
        is_report = self.ViewReportBtn.isChecked()
        self.view_dataset_combo.setEnabled(not is_all and not is_report)
        self.all_spectra_layout_combo.setEnabled(is_all)
        self.share_y_chk.setEnabled(is_all)

    def _on_view_mode_changed(self):
        self._sync_view_controls()
        self.render_current_view()

    def _update_scheme_label(self):
        if self._model_type() != str(pr.ModelType.TARGET):
            self.scheme_label.setText(f"{self._model_type()} scheme")
            return
        if self.custom_scheme is None:
            self.scheme_label.setText("No target scheme defined")
        else:
            self.scheme_label.setText(
                f"{self.custom_scheme.label} ({self.custom_scheme.n_species} species, {self.custom_scheme.n_rates} rates)"
            )

    def define_scheme_dialog(self):
        from .scheme_dialog import SchemeDialog

        init_txt = getattr(self.custom_scheme, "source_text", None) or None
        dlg = SchemeDialog(self, text=init_txt)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.scheme is not None:
            self.custom_scheme = dlg.scheme
            self._update_scheme_label()
            self._sync_taus_table_to_scheme(dlg.scheme)
            self._sync_constraints_ui()

    def _sync_taus_table_to_scheme(self, scheme):
        names = [f"tau_{r}" for r in scheme.parameter_names()]
        old = self._read_taus_table()
        self.taus_table.setRowCount(len(names))
        s = pr.get_settings()
        for r, pname in enumerate(names):
            val = old[0][r] if r < len(old[0]) else (_DEFAULT_TAUS[r] if r < len(_DEFAULT_TAUS) else 100.0)
            lb = old[1][0][r] if r < len(old[1][0]) else float(s.table_default_lb)
            ub = old[1][1][r] if r < len(old[1][1]) else float(s.table_default_ub)
            fix = old[2][r] if r < len(old[2]) else False
            self.taus_table.setItem(r, COL_TAU_PARAM, _ro_item(pname))
            self.taus_table.setItem(r, COL_TAU_VAL, _edit_item(format_lifetime(val)))
            self.taus_table.setItem(r, COL_TAU_ERR, _ro_item("", align_center=True))
            self.taus_table.setItem(r, COL_TAU_LB, _edit_item(f"{lb:g}"))
            self.taus_table.setItem(r, COL_TAU_UB, _edit_item(f"{ub:g}"))
            self.taus_table.setItem(r, COL_TAU_FIX, _check_item(fix))

    def _populate_taus_table(self, *, taus=None, bounds=None, fixed=None):
        s = pr.get_settings()
        if taus is None:
            n = max(1, int(s.n_components))
            taus_seq = [_DEFAULT_TAUS[i] if i < len(_DEFAULT_TAUS) else _DEFAULT_TAUS[-1] * 10 for i in range(n)]
        else:
            taus_seq = list(np.atleast_1d(taus))
        n = len(taus_seq)
        lo_seq = list(bounds[0]) if (bounds is not None and len(bounds) == 2) else [float(s.table_default_lb)] * n
        hi_seq = list(bounds[1]) if (bounds is not None and len(bounds) == 2) else [float(s.table_default_ub)] * n
        fix_seq = list(fixed) if fixed is not None else [bool(s.new_rows_fixed)] * n

        if self._model_type() == str(pr.ModelType.TARGET) and self.custom_scheme is not None:
            pnames = [f"tau_{r}" for r in self.custom_scheme.parameter_names()]
        else:
            pnames = [f"tau{i + 1}" for i in range(n)]

        self.taus_table.setRowCount(len(pnames))
        for r, pname in enumerate(pnames):
            v = taus_seq[r] if r < len(taus_seq) else 10.0 ** (r + 1)
            lb = lo_seq[r] if r < len(lo_seq) else float(s.table_default_lb)
            ub = hi_seq[r] if r < len(hi_seq) else float(s.table_default_ub)
            fx = bool(fix_seq[r]) if r < len(fix_seq) else False
            self.taus_table.setItem(r, COL_TAU_PARAM, _ro_item(pname))
            self.taus_table.setItem(r, COL_TAU_VAL, _edit_item(format_lifetime(v)))
            self.taus_table.setItem(r, COL_TAU_ERR, _ro_item("", align_center=True))
            self.taus_table.setItem(r, COL_TAU_LB, _edit_item(f"{lb:g}"))
            self.taus_table.setItem(r, COL_TAU_UB, _edit_item(f"{ub:g}"))
            self.taus_table.setItem(r, COL_TAU_FIX, _check_item(fx))

    def _read_taus_table(self) -> tuple[list[float], tuple[list[float], list[float]], list[bool]]:
        taus: list[float] = []
        lbs: list[float] = []
        ubs: list[float] = []
        fixed: list[bool] = []
        for r in range(self.taus_table.rowCount()):
            pname = _cell_text(self.taus_table, r, COL_TAU_PARAM) or f"tau{r + 1}"
            val_txt = _cell_text(self.taus_table, r, COL_TAU_VAL)
            taus.append(parse_lifetime(val_txt, field=pname))
            lb_txt = _cell_text(self.taus_table, r, COL_TAU_LB)
            ub_txt = _cell_text(self.taus_table, r, COL_TAU_UB)
            lbs.append(float(lb_txt) if lb_txt else 1e-5)
            ubs.append(float(ub_txt) if ub_txt else np.inf)
            fixed.append(_is_checked(self.taus_table, r, COL_TAU_FIX))
        return taus, (lbs, ubs), fixed

    def _add_tau_row(self):
        r = self.taus_table.rowCount()
        s = pr.get_settings()
        val = _DEFAULT_TAUS[r] if r < len(_DEFAULT_TAUS) else _DEFAULT_TAUS[-1] * 10
        self.taus_table.insertRow(r)
        self.taus_table.setItem(r, COL_TAU_PARAM, _ro_item(f"tau{r + 1}"))
        self.taus_table.setItem(r, COL_TAU_VAL, _edit_item(format_lifetime(val)))
        self.taus_table.setItem(r, COL_TAU_ERR, _ro_item("", align_center=True))
        self.taus_table.setItem(r, COL_TAU_LB, _edit_item(f"{s.table_default_lb:g}"))
        self.taus_table.setItem(r, COL_TAU_UB, _edit_item(f"{s.table_default_ub:g}"))
        self.taus_table.setItem(r, COL_TAU_FIX, _check_item(bool(s.new_rows_fixed)))
        self._sync_constraints_ui()

    def _remove_tau_row(self):
        if self.taus_table.rowCount() > 1:
            self.taus_table.removeRow(self.taus_table.rowCount() - 1)
            self._sync_constraints_ui()

    def _joint_species_labels(self) -> list[str]:
        if self._model_type() == str(pr.ModelType.TARGET) and self.custom_scheme is not None:
            return list(self.custom_scheme.species_labels())
        n = max(1, int(self.taus_table.rowCount()))
        if n <= 26:
            return [chr(ord("A") + i) for i in range(n)]
        return [f"S{i + 1}" for i in range(n)]

    def _sync_constraints_ui(self) -> None:
        if not hasattr(self, "SpectralConstraintsBtn"):
            return
        from .spectral_constraints_dialog import count_active_constraints, sync_constraint_entries

        n_sp = len(self._joint_species_labels())
        self._shared_constraints = sync_constraint_entries(self._shared_constraints, n_sp)
        for entry in self._entries:
            entry.spectral_constraints = sync_constraint_entries(entry.spectral_constraints, n_sp)

        if self._spectra_mode() == "shared":
            n_active = count_active_constraints(self._shared_constraints)
        else:
            n_active = sum(count_active_constraints(e.spectral_constraints) for e in self._entries)

        self.SpectralConstraintsBtn.setText(
            f"Spectral Constraints ({n_active})..." if n_active else "Spectral Constraints..."
        )
        self._btn_style(self.SpectralConstraintsBtn, "fit" if n_active else "neutral")

    def _entry_probe_and_range(self, entry: _DatasetRowEntry) -> tuple[np.ndarray | None, tuple[float, float] | None]:
        probe = None
        if entry.dataset is not None and getattr(entry.dataset, "probe", None) is not None:
            probe = np.asarray(entry.dataset.probe, dtype=float)
        prng = None
        if entry.probe_range_text.strip():
            try:
                pr_raw = _parse_range_cell(entry.probe_range_text, "probe_range")
                if pr_raw is not None and pr_raw[0] is not None and pr_raw[1] is not None:
                    prng = (float(pr_raw[0]), float(pr_raw[1]))
            except ValueError:
                prng = None
        return probe, prng

    def open_spectral_constraints_dialog(self, *, dataset_index: int | None = None):
        """Open ``SpectralConstraintsDialog`` for shared or per-dataset joint constraints."""
        from .spectral_constraints_dialog import DatasetConstraintContext, SpectralConstraintsDialog

        self._commit_inspector_to_row()
        sp_labels = self._joint_species_labels()
        self._sync_constraints_ui()

        if self._spectra_mode() == "shared":
            probe0, prng0 = (
                self._entry_probe_and_range(self._entries[0]) if self._entries else (None, None)
            )
            pu0 = _format_unit_display(self._entries[0].probe_unit) if self._entries else ""
            dlg = SpectralConstraintsDialog(
                self,
                species_labels=sp_labels,
                probe=probe0,
                probe_unit=pu0,
                probe_range=prng0,
                entries=self._shared_constraints,
                share_warp=self._shared_share_warp,
                apply_warp_to_gs=self._shared_apply_warp_to_gs,
                title="PyRATE-TA - Joint Shared Spectral Constraints",
            )
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self._shared_constraints = dlg.result_entries()
                self._shared_share_warp = dlg.result_share_warp()
                self._shared_apply_warp_to_gs = dlg.result_apply_warp_to_gs()
                self._sync_constraints_ui()
                if getattr(dlg, "_last_dir", None):
                    self._last_dir = dlg._last_dir
            return dlg

        if not self._entries:
            QMessageBox.information(
                self,
                "No datasets",
                "Add at least one dataset before configuring per-dataset spectral constraints.",
            )
            return None

        contexts: list[DatasetConstraintContext] = []
        for entry in self._entries:
            p_arr, prng = self._entry_probe_and_range(entry)
            contexts.append(
                DatasetConstraintContext(
                    label=entry.label,
                    species_labels=sp_labels,
                    probe=p_arr,
                    probe_unit=_format_unit_display(entry.probe_unit),
                    probe_range=prng,
                    entries=entry.spectral_constraints,
                    share_warp=entry.share_probe_warp,
                    apply_warp_to_gs=entry.apply_warp_to_gs,
                )
            )
        init_idx = (
            int(dataset_index)
            if (dataset_index is not None and 0 <= dataset_index < len(contexts))
            else (self._current_row if 0 <= self._current_row < len(contexts) else 0)
        )
        dlg = SpectralConstraintsDialog(
            self,
            contexts=contexts,
            initial_dataset_index=init_idx,
            title="PyRATE-TA - Per-Dataset Spectral Constraints",
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            for d, ctx in enumerate(dlg.contexts()):
                if d < len(self._entries):
                    self._entries[d].spectral_constraints = [e.copy() for e in ctx.entries]
                    self._entries[d].share_probe_warp = bool(ctx.share_warp)
                    self._entries[d].apply_warp_to_gs = bool(ctx.apply_warp_to_gs)
                    self._refresh_dataset_row(d)
            self._sync_inspector_from_row(self._current_row)
            self._sync_constraints_ui()
            if getattr(dlg, "_last_dir", None):
                self._last_dir = dlg._last_dir
        return dlg

    def _on_use_weights_toggled(self, on: bool):
        self.balance_combo.setEnabled(not bool(on))

    # ------------------------------------------------------------------ #
    #                         Fitting Execution                          #
    # ------------------------------------------------------------------ #
    def _collect_specs(self) -> tuple[list[pr.JointDatasetSpec], list[bool], list[bool], list[bool]]:
        self._commit_inspector_to_row()
        if not self._entries:
            raise ValueError("Add at least one dataset before running a joint fit.")
        specs: list[pr.JointDatasetSpec] = []
        fit_t0_flags: list[bool] = []
        fit_irf_flags: list[bool] = []
        eta_fixed_flags: list[bool] = []

        for r, entry in enumerate(self._entries):
            if entry.dataset is None:
                raise ValueError(
                    f"Row {r + 1} has no raw Dataset1D in memory (reopened offline session); "
                    "attach its .pdat file before refitting."
                )
            dr = _parse_range_cell(entry.delay_range_text, f"Row {r + 1} delay_range")
            if dr is None and entry.dataset is not None:
                delays = np.asarray(entry.dataset.delays, dtype=float).ravel()
                dr = (float(np.nanmin(delays)), float(np.nanmax(delays)))
            prng = _parse_range_cell(entry.probe_range_text, f"Row {r + 1} probe_range")
            t_min = float(entry.t_min_text) if entry.t_min_text.strip() and entry.t_min_text.strip().lower() not in ("none", "auto") else None
            irf = float(entry.irf_text) if entry.irf_text.strip() and entry.irf_text.strip().lower() not in ("none", "auto") else None
            c0 = _parse_c0_cell(entry.c0_text)
            eta_s = entry.eta_text.strip()
            eta = None if (not eta_s or eta_s.lower() == "auto") else float(eta_s)
            w_scale = float(entry.weight_scale_text or 1.0)

            clipped = _is_rising_edge_clipped(entry)
            fit_t0_flags.append((not entry.fix_t0) and (not clipped))
            fit_irf_flags.append((irf is not None) and (not entry.fix_irf) and (not clipped))
            eta_fixed_flags.append(bool(entry.fix_eta))
            art = bool(entry.coherent_artifact and not clipped)

            fs_arg = None
            zw_arg = None
            sm_arg = None
            if self._spectra_mode() == "independent" and entry.spectral_constraints:
                from .spectral_constraints_dialog import entries_to_engine_kwargs

                sc_kw = entries_to_engine_kwargs(
                    entry.spectral_constraints,
                    self._joint_species_labels(),
                    share_warp=entry.share_probe_warp,
                    apply_warp_to_gs=entry.apply_warp_to_gs,
                )
                fs_arg = sc_kw["fixed_spectra"]
                zw_arg = sc_kw["zero_windows"]
                sm_arg = sc_kw["sign_mask"]

            specs.append(
                pr.JointDatasetSpec(
                    data=entry.dataset,
                    label=entry.label or f"dataset_{r + 1}",
                    detector=int(entry.detector),
                    delay_range=dr,
                    probe_range=prng,
                    t_min=t_min,
                    t0=float(entry.t0),
                    irf_fwhm=irf,
                    coherent_artifact=art,
                    c0=c0,
                    eta=eta,
                    weight_scale=w_scale,
                    ground_state=entry.gs_spectrum,
                    em_spectrum=entry.em_spectrum,
                    fixed_spectra=fs_arg,
                    zero_windows=zw_arg,
                    sign_mask=sm_arg,
                )
            )
        return specs, fit_t0_flags, fit_irf_flags, eta_fixed_flags

    def run_joint_fit(self, *, preview: bool = False):
        """Validate UI inputs and execute joint multi-dataset optimisation or preview."""
        try:
            specs, fit_t0_flags, fit_irf_flags, eta_fixed_flags = self._collect_specs()
            taus, tau_bounds, fixed_lt = self._read_taus_table()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid joint fit inputs", str(exc))
            return None

        mt = self._model_type()
        if mt == str(pr.ModelType.TARGET) and self.custom_scheme is None:
            QMessageBox.information(
                self,
                "No target scheme",
                "Press 'Define Scheme...' to choose or write a compartmental scheme first.",
            )
            return None

        s_mode = self._spectra_mode()
        align_p = str(self.align_probes_combo.currentData() or "strict")
        t0_mode_sel = str(self.t0_sharing_combo.currentData() or "per_dataset")
        irf_mode_sel = str(self.irf_sharing_combo.currentData() or "per_dataset")
        fit_t0_arg: Any = "shared" if (t0_mode_sel == "shared" and any(fit_t0_flags)) else fit_t0_flags
        fit_irf_arg: Any = "shared" if (irf_mode_sel == "shared" and any(fit_irf_flags)) else fit_irf_flags

        use_w = bool(self.use_weights_chk.isChecked())
        bal = str(self.balance_combo.currentData() or "auto")
        eq_blocks = bool(self.equalize_blocks_chk.isChecked())
        method = str(self.method_combo.currentData() or "trf")

        progress = None
        cb = None
        if not preview:
            progress = QProgressDialog("Running joint multi-dataset fit...", "Cancel", 0, 0, self)
            progress.setWindowTitle("PyRATE-TA Joint Fit")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(300)
            progress.setAutoClose(True)

            def _progress_cb(n_eval: int, params, cost: float):
                if progress.wasCanceled():
                    raise _FitCancelled
                progress.setLabelText(
                    f"Joint fit: {n_eval} evaluation(s), cost {cost:.5g}\n"
                    + ", ".join(format_lifetime(v) for v in params[: len(taus)])
                )
                QApplication.processEvents()

            cb = _progress_cb

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            common_kw: dict[str, Any] = {
                "taus": taus,
                "spectra_mode": s_mode,
                "use_weights": use_w,
                "balance": bal,
                "equalize_dataset_weights": eq_blocks,
                "align_probes": align_p,
            }
            if s_mode == "shared" and self._shared_constraints:
                from .spectral_constraints_dialog import entries_to_engine_kwargs

                sc_kw = entries_to_engine_kwargs(
                    self._shared_constraints,
                    self._joint_species_labels(),
                    share_warp=self._shared_share_warp,
                    apply_warp_to_gs=self._shared_apply_warp_to_gs,
                )
                for k_sc in ("fixed_spectra", "zero_windows", "sign_mask"):
                    if sc_kw.get(k_sc) is not None:
                        common_kw[k_sc] = sc_kw[k_sc]
            if preview:
                result = pr.preview_global_joint(
                    specs,
                    model_type=mt,
                    scheme=self.custom_scheme if mt == str(pr.ModelType.TARGET) else None,
                    **common_kw,
                )
            else:
                fit_kw = {
                    **common_kw,
                    "fit_t0": fit_t0_arg,
                    "fit_irf": fit_irf_arg,
                    "fixed": fixed_lt,
                    "bounds": tau_bounds,
                    "method": method,
                    "callback": cb,
                }
                if s_mode == "shared":
                    fit_kw["eta_fixed"] = eta_fixed_flags
                if mt == str(pr.ModelType.TARGET):
                    result = pr.fit_target_joint(specs, scheme=self.custom_scheme, **fit_kw)
                else:
                    result = pr.fit_global_joint(specs, model_type=mt, **fit_kw)
        except _FitCancelled:
            self.status_banner.setText("Joint fit cancelled by user.")
            return None
        except Exception as exc:
            logger.debug("joint fit failed", exc_info=True)
            QMessageBox.critical(self, "Joint fit failed", str(exc))
            return None
        finally:
            QApplication.restoreOverrideCursor()
            if progress is not None:
                progress.close()

        self._apply_result_to_ui(result)
        return result

    def load_joint_result(self, loaded):
        """Populate list, Inspector, report, and plots from a reopened ``LoadedJointFit`` or live result."""
        self.clear_datasets()
        if str(getattr(loaded, "model_type", "")) == str(pr.ModelType.TARGET):
            stext = getattr(loaded, "scheme_text", None)
            skey = getattr(loaded, "scheme_key", None)
            if stext:
                self.custom_scheme = pr.scheme_from_text(stext)
            elif skey:
                self.custom_scheme = pr.get_scheme(skey)
        self._select_model_type(str(loaded.model_type))
        self._on_model_changed()

        s_mode = str(getattr(loaded, "spectra_mode", "independent"))
        idx_sm = self.spectra_mode_combo.findData(s_mode)
        if idx_sm >= 0:
            self.spectra_mode_combo.blockSignals(True)
            self.spectra_mode_combo.setCurrentIndex(idx_sm)
            self.spectra_mode_combo.blockSignals(False)

        labels = list(getattr(loaded, "labels", []) or [])
        c0_list = list(getattr(loaded, "c0_list", []) or [])
        etas = getattr(loaded, "etas", None)
        eta_fix = getattr(loaded, "eta_is_fixed", None)

        for d, sub in enumerate(loaded.datasets):
            src = getattr(sub, "source", None)
            sub_st = getattr(sub, "settings", {}) or {}
            ds_obj = None
            if src and Path(str(src)).is_file():
                try:
                    dt = sub_st.get("data_type") or "PDAT"
                    ds_obj = pm.load_1D(str(src), data_type=dt)
                except Exception:
                    ds_obj = None
            tu = str(sub_st.get("time_unit") or "ps")
            pu = str(sub_st.get("probe_unit") or "")
            pl = str(sub_st.get("probe_label") or "")
            su = str(sub_st.get("signal_unit") or "mOD")
            tu_disp = _format_unit_display(tu) or "ps"
            pu_disp = _format_unit_display(pu) or "probe"
            info_txt = f"{len(sub.t)}×{len(sub.probe)} ({tu_disp}, {pu_disp}, session)" if ds_obj is None else None
            self.add_dataset(
                ds_obj,
                path=src,
                label=labels[d] if d < len(labels) else f"dataset_{d + 1}",
                detector=int(getattr(sub, "detector", 0) or 0),
                delay_range=getattr(sub, "delay_range", None),
                probe_range=getattr(sub, "probe_range", None),
                t_min=getattr(sub, "t_min", None),
                t0=float(getattr(sub, "t0", 0.0) or 0.0),
                fix_t0=getattr(sub, "t0_err", None) is None,
                irf_fwhm=getattr(sub, "irf_fwhm", None),
                fix_irf=getattr(sub, "irf_err", None) is None,
                coherent_artifact=int(getattr(sub, "n_artifact", 0) or 0) > 0,
                c0=c0_list[d] if d < len(c0_list) else None,
                eta=float(etas[d]) if etas is not None and d < len(etas) else None,
                fix_eta=bool(eta_fix[d]) if eta_fix is not None and d < len(eta_fix) else (d == 0),
                info_override=info_txt,
                time_unit=tu,
                probe_unit=pu,
                probe_label=pl,
                signal_unit=su,
            )

        self._apply_result_to_ui(loaded)

        from .spectral_constraints_dialog import entries_from_fit_result

        n_sp = int(getattr(loaded, "n_kinetic", len(getattr(loaded, "taus", []))))
        if s_mode == "shared":
            sh_e, sh_w, sh_gs = entries_from_fit_result(loaded, n_sp)
            self._shared_constraints = sh_e
            self._shared_share_warp = sh_w
            self._shared_apply_warp_to_gs = sh_gs
        else:
            for d, sub in enumerate(loaded.datasets):
                if d < len(self._entries):
                    d_e, d_w, d_gs = entries_from_fit_result(sub, n_sp)
                    self._entries[d].spectral_constraints = d_e
                    self._entries[d].share_probe_warp = d_w
                    self._entries[d].apply_warp_to_gs = d_gs
                    self._refresh_dataset_row(d)
        self._sync_inspector_from_row(self._current_row)
        self._sync_constraints_ui()

    def _apply_result_to_ui(self, result):
        self.joint_result = result

        taus = np.atleast_1d(np.asarray(result.taus, dtype=float))
        errs = np.atleast_1d(np.asarray(result.tau_err, dtype=float))
        fixes = np.atleast_1d(np.asarray(result.is_fixed, dtype=bool))
        if self.taus_table.rowCount() != taus.size:
            self._populate_taus_table(taus=taus, fixed=fixes)
        for r in range(taus.size):
            self.taus_table.setItem(r, COL_TAU_VAL, _edit_item(format_lifetime(float(taus[r]))))
            e_txt = "" if (r >= errs.size or not np.isfinite(errs[r])) else f"{float(errs[r]):.4g}"
            self.taus_table.setItem(r, COL_TAU_ERR, _ro_item(e_txt, align_center=True))
            self.taus_table.setItem(r, COL_TAU_FIX, _check_item(bool(fixes[r])))

        etas = getattr(result, "etas", None)
        t0s = getattr(result, "t0s", None)
        irfs = getattr(result, "irf_fwhms", None)
        for d in range(min(len(result.datasets), len(self._entries))):
            entry = self._entries[d]
            if etas is not None and d < len(etas):
                entry.eta_text = f"{float(etas[d]):.4g}"
            if t0s is not None and d < len(t0s):
                entry.t0 = float(t0s[d])
            if irfs is not None and d < len(irfs) and irfs[d] is not None:
                entry.irf_text = f"{float(irfs[d]):.4g}"
            self._refresh_dataset_row(d)
        self._sync_inspector_from_row(self._current_row)

        self.view_dataset_combo.blockSignals(True)
        self.view_dataset_combo.clear()
        if str(getattr(result, "spectra_mode", "independent")) == "shared":
            self.view_dataset_combo.addItem("Shared Species Spectra", userData=("shared", -1))
        labels = list(getattr(result, "labels", []) or [f"dataset_{i + 1}" for i in range(len(result.datasets))])
        for d in range(len(result.datasets)):
            pu = _format_unit_display(self._entries[d].probe_unit) if d < len(self._entries) else ""
            unit_tag = f" ({pu})" if pu else ""
            self.view_dataset_combo.addItem(f"[{d + 1}] {labels[d]}{unit_tag}", userData=("dataset", d))
        self.view_dataset_combo.blockSignals(False)

        stat = getattr(result, "statistic", None)
        stat_str = str(stat) if stat is not None else ""
        conv_str = "Preview" if getattr(result, "report", None) is None else ("Converged" if result.converged else "NOT converged")
        id_str = ""
        if hasattr(result, "identifiable") and getattr(result, "identifiable", None) is not None:
            id_str = " | identifiable" if result.identifiable else " | underdetermined rates"
        self.status_banner.setText(
            f"{conv_str} ({result.model_type}, {len(result.datasets)} datasets{id_str}) — {stat_str}"
        )

        try:
            self.report_box.setPlainText(result.format_report())
        except Exception:
            self.report_box.setPlainText(result.summary())

        for btn in self._post_fit_buttons:
            btn.setEnabled(True)
        self._update_export_spectra_button()
        self._sync_view_controls()
        self.render_current_view()

    # ------------------------------------------------------------------ #
    #                          Visualisation                             #
    # ------------------------------------------------------------------ #
    def _dataset_for_plot(self, idx: int):
        sub = self.joint_result.datasets[idx]
        entry = self._entries[idx] if idx < len(self._entries) else None
        st = getattr(sub, "settings", {}) or {}

        base_units = dict(getattr(entry.dataset, "units", {}) or {}) if (entry and entry.dataset is not None) else {}
        if st.get("time_unit"):
            base_units["unitsT_ltx"] = st["time_unit"]
        elif entry is not None and entry.time_unit and not base_units.get("unitsT_ltx"):
            base_units["unitsT_ltx"] = entry.time_unit
        if st.get("probe_unit") and not base_units.get("unitsL_ltx"):
            base_units["unitsL_ltx"] = st["probe_unit"]
        elif entry is not None and entry.probe_unit and not base_units.get("unitsL_ltx"):
            base_units["unitsL_ltx"] = entry.probe_unit
        if st.get("probe_label") and not base_units.get("unitsL_lbl"):
            base_units["unitsL_lbl"] = st["probe_label"]
        elif entry is not None and entry.probe_label and not base_units.get("unitsL_lbl"):
            base_units["unitsL_lbl"] = entry.probe_label
        if st.get("signal_unit") and not base_units.get("unitsZ_ltx"):
            base_units["unitsZ_ltx"] = st["signal_unit"]
        elif entry is not None and entry.signal_unit and not base_units.get("unitsZ_ltx"):
            base_units["unitsZ_ltx"] = entry.signal_unit

        surf = np.asarray(sub.C, dtype=float) @ np.asarray(sub.S, dtype=float).T + np.asarray(sub.R, dtype=float)
        src = getattr(sub, "source", None) or (entry.path if entry is not None else None)
        return pm.Dataset1D(surf[:, :, None], np.asarray(sub.t, dtype=float), np.asarray(sub.probe, dtype=float), base_units, source=src)

    def _draw_into_figure(self, fig, *, popout: bool = False) -> None:
        res = self.joint_result
        if res is None:
            return
        pm.apply_style()
        try:
            fig.set_layout_engine(None)
        except Exception:
            pass
        fig.clear()
        want_gsb = bool(self.recover_gsb_chk.isChecked()) and not str(res.model_type).lower().startswith("parallel")

        if self.ViewAllSpectraBtn.isChecked():
            layout_kind = str(self.all_spectra_layout_combo.currentData() or "horizontal")
            pr.plot_joint_spectra(
                res,
                datasets=[self._dataset_for_plot(d) for d in range(len(res.datasets))],
                layout=layout_kind,
                sharey=bool(self.share_y_chk.isChecked()),
                recover_gsb=want_gsb,
                gs_spectra=[e.gs_spectrum for e in self._entries],
                em_spectra=[e.em_spectrum for e in self._entries],
                fig=fig,
            )
        else:
            choice = self.view_dataset_combo.currentData() or ("dataset", 0)
            kind, d_idx = choice
            sub_idx = 0 if kind == "shared" else int(d_idx)
            sub = res.datasets[sub_idx]
            ds_for_plot = self._dataset_for_plot(sub_idx)

            if self.ViewSpectraBtn.isChecked():
                ax = fig.add_subplot(111)
                if kind == "shared":
                    species_ds = pr.plot.as_fit_dataset(sub, ds_for_plot)
                    S_raw, taus, tau_err, is_fix, mtype = res.as_species_args()
                    S_plot = res.S_abs if (want_gsb and getattr(res, "S_abs", None) is not None) else S_raw
                    if want_gsb and getattr(res, "S_abs", None) is None:
                        entry0 = self._entries[0] if self._entries else None
                        gs = entry0.gs_spectrum if entry0 is not None else None
                        if gs is not None and len(gs) == len(species_ds.probe):
                            bleach = pr.compute_absolute_spectra(
                                S_raw, gs_spectrum=gs, probe=species_ds.probe, model_type=mtype
                            )
                            S_plot = bleach.S_abs
                    species_ds.plot_species_spectra(
                        S_plot, taus, tau_err, is_fix, mtype, ax=ax, species_labels=res.species_labels()
                    )
                    ax.set_title(f"Shared {res.spectra_kind}", fontsize=11, fontweight="bold")
                else:
                    species_ds = pr.plot.as_fit_dataset(sub, ds_for_plot)
                    S_raw, taus, tau_err, is_fix, mtype = sub.as_species_args()
                    S_plot = sub.S_abs if (want_gsb and getattr(sub, "S_abs", None) is not None) else S_raw
                    species_ds.plot_species_spectra(
                        S_plot, taus, tau_err, is_fix, mtype, ax=ax, species_labels=sub.species_labels()
                    )
                    lbl = res.labels[sub_idx] if sub_idx < len(res.labels) else f"dataset_{sub_idx + 1}"
                    ax.set_title(f"{sub.spectra_kind} - {lbl}", fontsize=11, fontweight="bold")
                fig.tight_layout(pad=0.8)
            elif self.ViewConcBtn.isChecked():
                ax = fig.add_subplot(111)
                pr.plot_concentrations(sub, ax=ax)
                lbl = res.labels[sub_idx] if sub_idx < len(res.labels) else f"dataset_{sub_idx + 1}"
                ax.set_title(f"Concentrations - {lbl}", fontsize=11, fontweight="bold")
                fig.tight_layout(pad=0.8)
            elif self.ViewTrioBtn.isChecked():
                if popout:
                    axes = fig.subplots(1, 3, sharey=True)
                    pr.plot.plot_data_fit_residuals(sub, ds_for_plot, ax=axes, fig=fig)
                    fig.tight_layout(pad=0.8, w_pad=0.6)
                else:
                    # 3 stacked landscape rows match the ~1:1 embedded WidgetPlot proportions cleanly.
                    axes = fig.subplots(3, 1, sharex=True)
                    pr.plot.plot_data_fit_residuals(sub, ds_for_plot, ax=axes, fig=fig)
                    delay_lbl = axes[0].get_ylabel()
                    axes[0].set_ylabel("")
                    axes[1].set_ylabel(delay_lbl)
                    axes[2].set_ylabel("")
                    for idx_ax, title_txt in enumerate(("(a) Data", "(b) Fit", "(c) Residuals (10x)")):
                        axes[idx_ax].set_title(title_txt, fontsize=10, fontweight="bold")
                        if idx_ax < 2:
                            axes[idx_ax].set_xlabel("")
                            axes[idx_ax].tick_params(axis="x", labelbottom=False)
                    fig.tight_layout(pad=0.6, h_pad=0.4)

    def render_current_view(self):
        """Render the active view into the embedded canvas or report text box."""
        res = self.joint_result
        if res is None:
            return
        if self.ViewReportBtn.isChecked():
            self.view_stack.setCurrentIndex(1)
            return
        self.view_stack.setCurrentIndex(0)
        fig = self.plot_area.figure
        try:
            self._draw_into_figure(fig, popout=False)
        except Exception as exc:
            logger.debug("joint plot render failed", exc_info=True)
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Plot error:\n{exc}", ha="center", va="center")
        try:
            from pymorgan.gui.theme import is_dark_palette, style_figure

            style_figure(fig, is_dark_palette())
        except Exception:
            pass
        self.plot_area.canvas.draw_idle()

    def popout_current_view(self):
        """Open the active view in a standalone Matplotlib figure window."""
        if self.joint_result is None or self.ViewReportBtn.isChecked():
            return
        import matplotlib.pyplot as plt

        if self.ViewTrioBtn.isChecked():
            figsize = (14.0, 4.6)
        elif self.ViewAllSpectraBtn.isChecked():
            m_ds = max(len(self.joint_result.datasets), 1)
            layout_kind = str(self.all_spectra_layout_combo.currentData() or "horizontal")
            if layout_kind == "horizontal":
                figsize = (min(max(5.2 * m_ds, 6.4), 16.5), 4.4)
            elif layout_kind == "vertical":
                figsize = (7.6, min(max(2.9 * m_ds, 4.4), 10.5))
            else:
                nrows = math.ceil(m_ds / 2)
                figsize = (10.0, 3.5 * max(nrows, 1))
        else:
            figsize = (8.5, 6.2)
        fig = plt.figure(figsize=figsize)
        self._draw_into_figure(fig, popout=True)
        plt.show(block=False)

    # ------------------------------------------------------------------ #
    #                  Sessions, Exports & Main Window                   #
    # ------------------------------------------------------------------ #
    def open_joint_session_dialog(self, path: str | Path | None = None):
        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Open Joint Fit Session",
                self._dialog_dir(),
                "PyRATE-TA fit session (*.prfit);;All files (*)",
            )
            if not chosen:
                return None
            path = chosen
            self._last_dir = str(Path(path).parent)
        try:
            loaded = pr.load_fit(path)
        except Exception as exc:
            QMessageBox.critical(self, "Open session failed", str(exc))
            return None
        if not isinstance(loaded, pr.LoadedJointFit):
            QMessageBox.information(
                self,
                "Single-dataset session",
                "Selected .prfit is a single-dataset session; open it from File -> Open fit session...",
            )
            return None
        self.load_joint_result(loaded)
        return loaded

    def save_joint_session_dialog(self, path: str | Path | None = None) -> Path | None:
        if self.joint_result is None:
            return None
        if path is None:
            default = pr.io.default_session_path(self.joint_result, self._dialog_dir())
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "Save Joint Fit Session",
                str(default),
                "PyRATE-TA fit session (*.prfit)",
            )
            if not chosen:
                return None
            path = chosen
            self._last_dir = str(Path(path).parent)
        written = pr.save_fit(path, self.joint_result)
        self.status_banner.setText(f"Saved joint session: {written.name}")
        return written

    def export_joint_spectra_dialog(
        self,
        target: str | Path | None = None,
        *,
        combined: bool | None = None,
    ):
        """Export DAS/EAS/SAS spectra across all joint datasets (CSV, folder, or .zip)."""
        if self.joint_result is None:
            return None
        kind = getattr(self.joint_result, "spectra_kind", "spectra")
        want_zip = False
        if target is None:
            default_name = f"joint_{kind}.csv"
            chosen, flt = QFileDialog.getSaveFileName(
                self,
                f"Export Joint {kind}",
                str(Path(self._dialog_dir()) / default_name),
                "Combined side-by-side CSV (*.csv);;Separate CSV per dataset in ZIP (*.zip);;Separate CSV per dataset in folder (*)",
            )
            if not chosen:
                return None
            target_p = Path(chosen)
            self._last_dir = str(target_p.parent)
            if target_p.suffix.lower() == ".zip" or "ZIP" in flt:
                want_zip = True
                dest = target_p if target_p.suffix.lower() == ".zip" else target_p.with_suffix(".zip")
                combined_arg: bool | None = False
            elif "folder" in flt.lower() or target_p.suffix == "":
                dest = target_p.parent if target_p.suffix else target_p
                combined_arg = False
            else:
                dest = target_p
                combined_arg = True
        else:
            dest = Path(target)
            want_zip = dest.suffix.lower() == ".zip"
            combined_arg = combined

        ds_list = [e.dataset for e in self._entries] if all(e.dataset is not None for e in self._entries) else None
        out = self.joint_result.export_spectra(
            dest,
            datasets=ds_list,
            combined=combined_arg,
            as_zip=want_zip,
            recover_gsb=bool(self.recover_gsb_chk.isChecked()),
            gs_spectrum=[e.gs_spectrum for e in self._entries],
            em_spectrum=[e.em_spectrum for e in self._entries],
        )
        if isinstance(out, tuple):
            msg = f"Exported {len(out)} {kind} CSV file(s) to {out[0].parent}"
        else:
            msg = f"Exported {kind}: {Path(out).name}"
        self.status_banner.setText(msg)
        return out

    def export_joint_results_dialog(self, target: str | Path | None = None):
        if self.joint_result is None:
            return None
        want_zip = False
        if target is None:
            chosen, flt = QFileDialog.getSaveFileName(
                self,
                "Export Joint Fit Results",
                str(Path(self._dialog_dir()) / "joint_fit_results.zip"),
                "ZIP archive (*.zip);;Folder (select any file inside)",
            )
            if not chosen:
                return None
            target_p = Path(chosen)
            want_zip = target_p.suffix.lower() == ".zip" or "ZIP" in flt
            dest = target_p if want_zip else target_p.parent
            self._last_dir = str(target_p.parent)
        else:
            dest = Path(target)
            want_zip = dest.suffix.lower() == ".zip"

        ds_list = [e.dataset for e in self._entries] if all(e.dataset is not None for e in self._entries) else None
        paths = self.joint_result.export_results(
            dest,
            datasets=ds_list,
            recover_gsb=bool(self.recover_gsb_chk.isChecked()),
            as_zip=want_zip,
        )
        self.status_banner.setText(
            f"Exported joint bundle to {(paths.archive or paths.summary).name}"
        )
        return paths

    def export_joint_script_dialog(self, path: str | Path | None = None) -> Path | None:
        if self.joint_result is None:
            return None
        if path is None:
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "Export Joint Fit as Python Script",
                str(Path(self._dialog_dir()) / "joint_analysis.py"),
                "Python scripts (*.py);;All files (*)",
            )
            if not chosen:
                return None
            path = chosen
            self._last_dir = str(Path(path).parent)
        ds_list = [e.dataset for e in self._entries] if all(e.dataset is not None for e in self._entries) else None
        written = self.joint_result.export_script(path, datasets=ds_list)
        self.status_banner.setText(f"Exported script: {written.name}")
        return written

    def copy_joint_script(self) -> str | None:
        if self.joint_result is None:
            return None
        ds_list = [e.dataset for e in self._entries] if all(e.dataset is not None for e in self._entries) else None
        text = self.joint_result.to_python_script(datasets=ds_list)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self.status_banner.setText("Joint Python script copied to clipboard.")
        return text

    def send_selected_to_main_window(self):
        """Send the selected dataset sub-fit back into MainWindow for fine inspection."""
        if self.joint_result is None:
            return
        par = self.parent()
        if par is None or not hasattr(par, "adopt_joint_subfit"):
            return
        choice = self.view_dataset_combo.currentData() or ("dataset", 0)
        d_idx = 0 if choice[0] == "shared" else int(choice[1])
        sub_fit = self.joint_result.datasets[d_idx]
        ds_to_send = self._dataset_for_plot(d_idx)
        entry = self._entries[d_idx] if d_idx < len(self._entries) else None
        path = entry.path if entry is not None else None
        par.adopt_joint_subfit(ds_to_send, sub_fit, path=path, custom_scheme=self.custom_scheme)
        self.status_banner.setText(f"Loaded dataset [{d_idx + 1}] sub-fit in main window.")
