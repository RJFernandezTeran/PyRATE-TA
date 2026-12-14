"""Interactive dialog for pinning fixed reference spectra, probe warps & spectral constraints."""

from __future__ import annotations

import os
import re

os.environ.setdefault("QT_API", "pyqt6")

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..fit.spectral_constraints import (
    ReferenceSpectrumSpec,
    extract_species_spectrum,
    warp_coeff_count,
    warp_probe_coordinates,
)
from ..io.reference import evaluate_reference_pchip, load_reference_spectrum
from ..log import get_logger
from .mw_common import button_stylesheet

logger = get_logger(__name__)

COL_SPECIES = 0
COL_REF = 1
COL_SCALE_MODE = 2
COL_SCALE_VAL = 3
COL_KIND = 4
COL_WARP = 5
COL_SHIFT = 6
COL_FIT_SHIFT = 7
COL_SHIFT_BND = 8
COL_SIGN = 9
COL_ZERO_WIN = 10

_NUM_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_PAIR_SEP_RE = re.compile(rf"^\s*\[?\(?\s*({_NUM_RE})\s*(?:\.\.|:|\bto\b|,|-)\s*({_NUM_RE})\s*\)?\]?\s*$", re.IGNORECASE)


@dataclass
class SpeciesConstraintEntry:
    """Editable per-species constraint state used by ``MainWindow`` and ``JointFitDialog``."""

    ref_x: np.ndarray | None = None
    ref_y: np.ndarray | None = None
    ref_label: str | None = None
    source_path: str | None = None
    scale_mode: str = "free"  # "free" | "non_negative" | "fixed"
    fixed_scale: float = 1.0
    ref_kind: str = "difference"  # "difference" | "absorption"
    warp_mode: str = "constant"  # "constant" | "reciprocal" | "linear" | "quadratic"
    shift_text: str = "0"
    fit_shift: bool = False
    max_shift_text: str = ""
    sign_constraint: int = 0  # 0 | 1 | -1
    zero_windows_text: str = ""

    @property
    def has_reference(self) -> bool:
        return self.ref_x is not None and self.ref_y is not None

    @property
    def is_active(self) -> bool:
        return bool(
            self.has_reference
            or self.sign_constraint != 0
            or bool(self.zero_windows_text.strip())
        )

    def copy(self) -> SpeciesConstraintEntry:
        return SpeciesConstraintEntry(
            ref_x=None if self.ref_x is None else np.asarray(self.ref_x, dtype=float).copy(),
            ref_y=None if self.ref_y is None else np.asarray(self.ref_y, dtype=float).copy(),
            ref_label=self.ref_label,
            source_path=self.source_path,
            scale_mode=self.scale_mode,
            fixed_scale=float(self.fixed_scale),
            ref_kind=self.ref_kind,
            warp_mode=self.warp_mode,
            shift_text=self.shift_text,
            fit_shift=bool(self.fit_shift),
            max_shift_text=self.max_shift_text,
            sign_constraint=int(self.sign_constraint),
            zero_windows_text=self.zero_windows_text,
        )


@dataclass
class DatasetConstraintContext:
    """Constraint state for one dataset (or shared-spectra model) inside the dialog."""

    label: str
    species_labels: list[str]
    probe: np.ndarray | None = None
    probe_unit: str = ""
    probe_range: tuple[float, float] | None = None
    entries: list[SpeciesConstraintEntry] = field(default_factory=list)
    share_warp: bool = False
    apply_warp_to_gs: bool = True


def sync_constraint_entries(
    entries: list[SpeciesConstraintEntry] | None,
    n_species: int,
) -> list[SpeciesConstraintEntry]:
    """Resize a list of ``SpeciesConstraintEntry`` to ``n_species``, preserving existing rows."""
    cur = list(entries or [])
    out: list[SpeciesConstraintEntry] = []
    for i in range(max(0, int(n_species))):
        out.append(cur[i].copy() if i < len(cur) else SpeciesConstraintEntry())
    return out


def count_active_constraints(entries: list[SpeciesConstraintEntry] | None) -> int:
    """Count how many species rows carry a pinned reference, sign, or zero window."""
    if not entries:
        return 0
    return sum(1 for e in entries if e.is_active)


def parse_zero_windows_text(text: str) -> list[tuple[float, float]]:
    """Parse ``'400-430; 680-750'`` or ``'-20..-5'`` into sorted ``(lo, hi)`` pairs."""
    raw = str(text or "").strip()
    if not raw:
        return []
    chunks = [c.strip() for c in raw.split(";") if c.strip()]
    if len(chunks) == 1 and "," in chunks[0]:
        # Support comma-separated intervals such as "400-430, 680-750" when each piece is an interval
        sub = [p.strip() for p in chunks[0].split(",") if p.strip()]
        if all(_PAIR_SEP_RE.match(p) for p in sub):
            chunks = sub
    out: list[tuple[float, float]] = []
    for chunk in chunks:
        m = _PAIR_SEP_RE.match(chunk)
        if not m:
            raise ValueError(
                f"Invalid zero-absorption interval {chunk!r}; expected 'lo-hi' or 'lo..hi' (separated by ';')."
            )
        a, b = float(m.group(1)), float(m.group(2))
        if not (np.isfinite(a) and np.isfinite(b)):
            raise ValueError(f"Zero-absorption interval bounds must be finite, got {chunk!r}")
        lo, hi = sorted((a, b))
        out.append((lo, hi))
    return out


def parse_shift_text(text: str, warp_mode: str) -> float | tuple[float, ...]:
    """Parse shift text into a scalar or tuple of Legendre warp coefficients."""
    s = str(text or "").strip()
    if not s:
        return 0.0
    parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
    vals = [float(p) for p in parts]
    if not vals:
        return 0.0
    n_w = warp_coeff_count(warp_mode)
    if len(vals) > n_w:
        raise ValueError(
            f"Shift has {len(vals)} value(s), expected at most {n_w} for warp mode {warp_mode!r}."
        )
    if len(vals) == 1:
        return float(vals[0])
    return tuple(vals)


def parse_max_shift_bounds(
    text: str,
    init_shift: float | tuple[float, ...],
) -> tuple[float, float] | None:
    """Parse optional ``± Max`` bound text into a ``(lo, hi)`` pair around ``c0``."""
    s = str(text or "").strip()
    if not s or s.lower() == "auto":
        return None
    parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
    c0 = float(init_shift[0]) if isinstance(init_shift, tuple) else float(init_shift)
    if len(parts) == 1:
        mag = abs(float(parts[0]))
        if mag <= 0.0 or not np.isfinite(mag):
            raise ValueError(f"Shift bound radius must be positive and finite, got {text!r}")
        return (c0 - mag, c0 + mag)
    if len(parts) == 2:
        lo, hi = sorted((float(parts[0]), float(parts[1])))
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ValueError(f"Shift bounds must satisfy lo < hi, got {text!r}")
        return (lo, hi)
    raise ValueError(f"Invalid shift bound {text!r}; enter a radius (e.g. '5') or 'lo, hi'.")


def entries_to_engine_kwargs(
    entries: list[SpeciesConstraintEntry] | None,
    species_labels: list[str],
    *,
    share_warp: bool = False,
    apply_warp_to_gs: bool = True,
) -> dict[str, Any]:
    """Convert GUI ``SpeciesConstraintEntry`` rows to engine kwargs."""
    if not entries:
        return {"fixed_spectra": None, "zero_windows": None, "sign_mask": None}

    n_sp = len(species_labels)
    fixed_spectra: dict[int, ReferenceSpectrumSpec] = {}
    zero_windows: dict[int, list[tuple[float, float]]] = {}
    sign_list = [0] * n_sp

    for idx in range(min(n_sp, len(entries))):
        e = entries[idx]
        if e.has_reference:
            if e.scale_mode == "fixed":
                scale_arg: Any = float(e.fixed_scale)
            elif e.scale_mode == "non_negative":
                scale_arg = "non_negative"
            else:
                scale_arg = "free"

            init_shift = parse_shift_text(e.shift_text, e.warp_mode)
            sh_bounds = parse_max_shift_bounds(e.max_shift_text, init_shift) if e.fit_shift else None
            fit_sh_arg: bool | str = ("shared" if share_warp else True) if e.fit_shift else False

            fixed_spectra[idx] = ReferenceSpectrumSpec(
                spectrum=(np.asarray(e.ref_x, dtype=float), np.asarray(e.ref_y, dtype=float)),
                scale=scale_arg,
                kind=e.ref_kind,  # type: ignore[arg-type]
                shift=init_shift,
                fit_shift=fit_sh_arg,  # type: ignore[arg-type]
                warp_mode=e.warp_mode,  # type: ignore[arg-type]
                shift_bounds=sh_bounds,
                apply_shared_warp_to_gs=bool(apply_warp_to_gs),
                label=e.ref_label,
                source_path=e.source_path,
            )
        else:
            if e.sign_constraint != 0:
                sign_list[idx] = int(np.sign(e.sign_constraint))
            wins = parse_zero_windows_text(e.zero_windows_text)
            if wins:
                zero_windows[idx] = wins

    return {
        "fixed_spectra": fixed_spectra or None,
        "zero_windows": zero_windows or None,
        "sign_mask": sign_list if any(v != 0 for v in sign_list) else None,
    }


def entries_from_fit_result(
    fit: Any,
    n_species: int,
) -> tuple[list[SpeciesConstraintEntry], bool, bool]:
    """Reconstruct ``(entries, share_warp, apply_warp_to_gs)`` from a fit or session."""
    entries = [SpeciesConstraintEntry() for _ in range(max(0, int(n_species)))]
    share_warp = False
    apply_warp_to_gs = True
    if fit is None:
        return entries, share_warp, apply_warp_to_gs

    meta = getattr(fit, "meta", None) if not hasattr(fit, "fixed_spectra_info") else None
    fs_info = getattr(fit, "fixed_spectra_info", None)
    if fs_info is None and isinstance(meta, dict):
        fs_info = meta.get("fixed_spectra_info")
    ref_curves = getattr(fit, "reference_spectra", None) or {}
    zw = getattr(fit, "zero_windows", None)
    if zw is None and isinstance(meta, dict):
        zw = meta.get("zero_windows")
    sm = getattr(fit, "sign_mask", None)
    if sm is None and isinstance(meta, dict):
        sm = meta.get("sign_mask")

    if isinstance(fs_info, dict):
        for k_raw, info in fs_info.items():
            k = int(k_raw)
            if not (0 <= k < len(entries)):
                continue
            rx_ry = ref_curves.get(k) if isinstance(ref_curves, dict) else None
            if rx_ry is None and isinstance(ref_curves, dict):
                rx_ry = ref_curves.get(str(k))
            if rx_ry is None and getattr(fit, "probe", None) is not None and getattr(fit, "S", None) is not None:
                rx_ry = (np.asarray(fit.probe, dtype=float), np.asarray(fit.S, dtype=float)[:, k])
            if rx_ry is None:
                continue
            fit_sh = info.get("fit_shift", False)
            if fit_sh == "shared":
                share_warp = True
            apply_warp_to_gs = bool(info.get("apply_shared_warp_to_gs", True))
            coeffs = info.get("shift_coeffs") or [0.0]
            sh_txt = ", ".join(f"{float(c):.5g}" for c in coeffs)
            entries[k] = SpeciesConstraintEntry(
                ref_x=np.asarray(rx_ry[0], dtype=float).copy(),
                ref_y=np.asarray(rx_ry[1], dtype=float).copy(),
                ref_label=info.get("label"),
                source_path=info.get("source_path"),
                scale_mode=str(info.get("scale_mode", "free")),
                fixed_scale=float(info.get("scale", 1.0)),
                ref_kind=str(info.get("kind", "difference")),
                warp_mode=str(info.get("warp_mode", "constant")),
                shift_text=sh_txt,
                fit_shift=bool(fit_sh),
                max_shift_text="",
            )

    if isinstance(zw, dict):
        for k_raw, wins in zw.items():
            k = int(k_raw)
            if 0 <= k < len(entries) and not entries[k].has_reference:
                entries[k].zero_windows_text = "; ".join(
                    f"{float(a):g}..{float(b):g}" for a, b in wins
                )

    if sm is not None:
        sm_arr = np.atleast_1d(np.asarray(sm, dtype=int)).ravel()
        for k in range(min(len(entries), sm_arr.size)):
            if not entries[k].has_reference:
                entries[k].sign_constraint = int(np.sign(sm_arr[k]))

    return entries, share_warp, apply_warp_to_gs


class SpectralConstraintsDialog(QDialog):
    """Dedicated dialog for attaching known spectra, probe warps, sign & zero windows."""

    def __init__(
        self,
        parent=None,
        *,
        contexts: list[DatasetConstraintContext] | None = None,
        species_labels: list[str] | None = None,
        probe: np.ndarray | None = None,
        probe_unit: str = "",
        probe_range: tuple[float, float] | None = None,
        entries: list[SpeciesConstraintEntry] | None = None,
        share_warp: bool = False,
        apply_warp_to_gs: bool = True,
        initial_dataset_index: int = 0,
        title: str = "PyRATE-TA - Spectral Constraints & Reference Spectra",
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._dark = self._is_dark_theme()
        self._last_dir: str = getattr(parent, "_last_dir", None) or str(Path.home())
        self._syncing_table = False

        if contexts is not None:
            self._contexts = [
                DatasetConstraintContext(
                    label=c.label,
                    species_labels=list(c.species_labels),
                    probe=None if c.probe is None else np.asarray(c.probe, dtype=float),
                    probe_unit=c.probe_unit,
                    probe_range=c.probe_range,
                    entries=sync_constraint_entries(c.entries, len(c.species_labels)),
                    share_warp=bool(c.share_warp),
                    apply_warp_to_gs=bool(c.apply_warp_to_gs),
                )
                for c in contexts
            ]
        else:
            sp_lbls = list(species_labels or ["A", "B"])
            self._contexts = [
                DatasetConstraintContext(
                    label="Dataset",
                    species_labels=sp_lbls,
                    probe=None if probe is None else np.asarray(probe, dtype=float),
                    probe_unit=probe_unit,
                    probe_range=probe_range,
                    entries=sync_constraint_entries(entries, len(sp_lbls)),
                    share_warp=bool(share_warp),
                    apply_warp_to_gs=bool(apply_warp_to_gs),
                )
            ]

        self._cur_ctx_idx = max(0, min(int(initial_dataset_index), len(self._contexts) - 1))
        self._build_ui()
        self._load_context_to_ui(self._cur_ctx_idx)
        self.resize(1320, 720)

    @staticmethod
    def _is_dark_theme() -> bool:
        try:
            from pymorgan.gui.theme import is_dark_palette

            return bool(is_dark_palette())
        except Exception:
            return False

    def _style_btn(self, btn: QPushButton, palette: str = "neutral", font_size: str = "11px") -> None:
        btn.setStyleSheet(button_stylesheet(palette, self._dark, font_size=font_size))

    # ------------------------------------------------------------------ #
    #                             Result API                             #
    # ------------------------------------------------------------------ #
    def contexts(self) -> list[DatasetConstraintContext]:
        return self._contexts

    def result_entries(self) -> list[SpeciesConstraintEntry]:
        return [e.copy() for e in self._contexts[0].entries]

    def result_share_warp(self) -> bool:
        return bool(self._contexts[0].share_warp)

    def result_apply_warp_to_gs(self) -> bool:
        return bool(self._contexts[0].apply_warp_to_gs)

    # ------------------------------------------------------------------ #
    #                             UI Layout                              #
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        from pymorgan.gui.widgetplot import WidgetPlot

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header + optional dataset selector (for joint independent mode)
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.ds_label = QLabel("Dataset:", self)
        self.ds_combo = QComboBox(self)
        for i, ctx in enumerate(self._contexts):
            u_sfx = f" ({ctx.probe_unit})" if ctx.probe_unit else ""
            self.ds_combo.addItem(f"[{i + 1}] {ctx.label}{u_sfx}", userData=i)
        self.ds_combo.setCurrentIndex(self._cur_ctx_idx)
        multi_ds = len(self._contexts) > 1
        self.ds_label.setVisible(multi_ds)
        self.ds_combo.setVisible(multi_ds)
        top_row.addWidget(self.ds_label)
        top_row.addWidget(self.ds_combo)

        hint = QLabel(
            "Pin species to known 1D reference spectra (with optional probe-axis shift/warp), "
            "or constrain unpinned species with sign bounds and zero-absorption windows.",
            self,
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b; font-size: 11px;")
        top_row.addWidget(hint, stretch=1)
        root.addLayout(top_row)

        # 11-column per-species constraint table
        self.table = QTableWidget(0, 11, self)
        self.table.setHorizontalHeaderLabels(
            [
                "Species",
                "Reference Spectrum",
                "Scale Mode",
                "Scale Val",
                "Ref. Kind",
                "Warp",
                "Shift",
                "Fit Shift?",
                "± Bound",
                "Sign",
                "Zero Windows",
            ]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(COL_REF, QHeaderView.ResizeMode.Stretch)
        for col, width in (
            (COL_SPECIES, 64),
            (COL_SCALE_MODE, 128),
            (COL_SCALE_VAL, 64),
            (COL_KIND, 112),
            (COL_WARP, 110),
            (COL_SHIFT, 80),
            (COL_FIT_SHIFT, 62),
            (COL_SHIFT_BND, 64),
            (COL_SIGN, 118),
            (COL_ZERO_WIN, 150),
        ):
            self.table.setColumnWidth(col, width)
        self.table.setMinimumHeight(180)
        root.addWidget(self.table, stretch=2)

        # Shared calibration toggles
        warp_row = QHBoxLayout()
        warp_row.setSpacing(14)
        self.share_warp_chk = QCheckBox(
            "Share single spectrometer calibration warp across pinned references", self
        )
        self.share_warp_chk.setToolTip(
            "Tie all 'Fit Shift?' pinned references on this dataset to one common probe-axis warp"
        )
        self.apply_gs_warp_chk = QCheckBox(
            "Also apply shared warp to steady-state bleach reference", self
        )
        self.apply_gs_warp_chk.setToolTip(
            "Shift/warp the ground-state absorption reference together with the shared spectrometer calibration"
        )
        warp_row.addWidget(self.share_warp_chk)
        warp_row.addWidget(self.apply_gs_warp_chk)
        warp_row.addStretch()
        root.addLayout(warp_row)

        # Embedded preview plot
        preview_frame = QFrame(self)
        preview_frame.setFrameShape(QFrame.Shape.StyledPanel)
        pv_lay = QVBoxLayout(preview_frame)
        pv_lay.setContentsMargins(4, 4, 4, 4)
        pv_lay.setSpacing(2)
        self.preview_plot = WidgetPlot(preview_frame, show_toolbar=False)
        self.preview_plot.setMinimumHeight(230)
        self.preview_plot.setMaximumHeight(285)
        pv_lay.addWidget(self.preview_plot)
        root.addWidget(preview_frame, stretch=2)

        # Bottom action buttons
        btn_row = QHBoxLayout()
        self.ClearAllBtn = QPushButton("Clear All", self)
        self.CancelBtn = QPushButton("Cancel", self)
        self.OkBtn = QPushButton("OK", self)
        self._style_btn(self.ClearAllBtn, "clear")
        self._style_btn(self.CancelBtn, "neutral")
        self._style_btn(self.OkBtn, "fit")
        self.OkBtn.setDefault(True)
        btn_row.addWidget(self.ClearAllBtn)
        btn_row.addStretch()
        btn_row.addWidget(self.CancelBtn)
        btn_row.addWidget(self.OkBtn)
        root.addLayout(btn_row)

        # Wiring
        self.ds_combo.currentIndexChanged.connect(self._on_dataset_switched)
        self.share_warp_chk.toggled.connect(self._on_share_warp_toggled)
        self.apply_gs_warp_chk.toggled.connect(self._on_apply_gs_toggled)
        self.ClearAllBtn.clicked.connect(self._clear_current_context)
        self.CancelBtn.clicked.connect(self.reject)
        self.OkBtn.clicked.connect(self._on_accept)

    def _current_context(self) -> DatasetConstraintContext:
        return self._contexts[self._cur_ctx_idx]

    def _load_context_to_ui(self, idx: int) -> None:
        self._cur_ctx_idx = int(idx)
        ctx = self._current_context()
        self._syncing_table = True
        try:
            u_sfx = f" ({ctx.probe_unit})" if ctx.probe_unit else ""
            self.table.setHorizontalHeaderItem(COL_SHIFT, QTableWidgetItem(f"Shift{u_sfx}"))
            self.table.setHorizontalHeaderItem(
                COL_ZERO_WIN, QTableWidgetItem(f"Zero Windows{u_sfx}")
            )
            self.share_warp_chk.setChecked(bool(ctx.share_warp))
            self.apply_gs_warp_chk.setChecked(bool(ctx.apply_warp_to_gs))
            self.apply_gs_warp_chk.setEnabled(bool(ctx.share_warp))

            for r in range(self.table.rowCount()):
                self._clear_row_widgets(r)
            self.table.clearContents()
            self.table.setRowCount(len(ctx.species_labels))
            for row, sp_lbl in enumerate(ctx.species_labels):
                self._populate_row(row, sp_lbl, ctx.entries[row])
            self.table.viewport().update()
        finally:
            self._syncing_table = False
        self._refresh_preview()

    def _clear_row_widgets(self, row: int) -> None:
        for col in range(1, self.table.columnCount()):
            old = self.table.cellWidget(row, col)
            if old is not None:
                self.table.removeCellWidget(row, col)
                old.hide()
                old.setParent(None)
                old.deleteLater()

    def _populate_row(self, row: int, sp_lbl: str, entry: SpeciesConstraintEntry) -> None:
        self._clear_row_widgets(row)
        sp_item = QTableWidgetItem(f"{row + 1}: {sp_lbl}")
        sp_item.setFlags(sp_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        sp_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(row, COL_SPECIES, sp_item)

        # Col 1: Reference picker cell widget (unparented so setCellWidget parents to viewport)
        ref_w = QWidget()
        ref_lay = QHBoxLayout(ref_w)
        ref_lay.setContentsMargins(3, 2, 3, 2)
        ref_lay.setSpacing(3)
        lbl_txt = entry.ref_label or ("array" if entry.has_reference else "(none)")
        ref_lbl = QLabel(lbl_txt, ref_w)
        ref_lbl.setMinimumWidth(45)
        ref_lbl.setToolTip(entry.source_path or lbl_txt)
        if not entry.has_reference:
            ref_lbl.setStyleSheet("color: #64748b;")
        file_btn = QPushButton("File...", ref_w)
        prfit_btn = QPushButton(".prfit...", ref_w)
        clr_btn = QPushButton("×", ref_w)
        clr_btn.setFixedWidth(22)
        self._style_btn(file_btn, "load", "10px")
        self._style_btn(prfit_btn, "neutral", "10px")
        self._style_btn(clr_btn, "remove", "10px")
        clr_btn.setEnabled(entry.has_reference)
        ref_lay.addWidget(ref_lbl, stretch=1)
        ref_lay.addWidget(file_btn)
        ref_lay.addWidget(prfit_btn)
        ref_lay.addWidget(clr_btn)
        file_btn.clicked.connect(lambda _c=False, r=row: self._attach_file(r))
        prfit_btn.clicked.connect(lambda _c=False, r=row: self._attach_prfit(r))
        clr_btn.clicked.connect(lambda _c=False, r=row: self._clear_reference(r))
        self.table.setCellWidget(row, COL_REF, ref_w)

        # Col 2: Scale Mode
        sc_combo = QComboBox()
        sc_combo.addItem("Free", userData="free")
        sc_combo.addItem("Non-negative (≥ 0)", userData="non_negative")
        sc_combo.addItem("Fixed", userData="fixed")
        idx_sc = max(0, sc_combo.findData(entry.scale_mode))
        sc_combo.setCurrentIndex(idx_sc)
        sc_combo.setEnabled(entry.has_reference)
        sc_combo.currentIndexChanged.connect(lambda _i, r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_SCALE_MODE, sc_combo)

        # Col 3: Scale Val
        sc_edit = QLineEdit(f"{float(entry.fixed_scale):g}")
        sc_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sc_edit.setEnabled(entry.has_reference and entry.scale_mode == "fixed")
        sc_edit.editingFinished.connect(lambda r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_SCALE_VAL, sc_edit)

        # Col 4: Ref Kind
        kind_combo = QComboBox()
        kind_combo.addItem("Difference", userData="difference")
        kind_combo.addItem("Pure absorption", userData="absorption")
        kind_combo.setCurrentIndex(max(0, kind_combo.findData(entry.ref_kind)))
        kind_combo.setEnabled(entry.has_reference)
        kind_combo.currentIndexChanged.connect(lambda _i, r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_KIND, kind_combo)

        # Col 5: Warp Mode
        warp_combo = QComboBox()
        warp_combo.addItem("Constant", userData="constant")
        warp_combo.addItem("Reciprocal (1/x)", userData="reciprocal")
        warp_combo.addItem("Linear", userData="linear")
        warp_combo.addItem("Quadratic", userData="quadratic")
        warp_combo.setCurrentIndex(max(0, warp_combo.findData(entry.warp_mode)))
        warp_combo.setEnabled(entry.has_reference)
        warp_combo.currentIndexChanged.connect(lambda _i, r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_WARP, warp_combo)

        # Col 6: Shift
        sh_edit = QLineEdit(entry.shift_text)
        sh_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sh_edit.setToolTip("Probe shift c0 (or comma-separated c0, c1[, c2] for linear/quadratic warps)")
        sh_edit.setEnabled(entry.has_reference)
        sh_edit.editingFinished.connect(lambda r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_SHIFT, sh_edit)

        # Col 7: Fit Shift?
        fit_chk_w = QWidget()
        fit_chk_lay = QHBoxLayout(fit_chk_w)
        fit_chk_lay.setContentsMargins(0, 0, 0, 0)
        fit_chk_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        fit_chk = QCheckBox(fit_chk_w)
        fit_chk.setChecked(bool(entry.fit_shift))
        fit_chk.setEnabled(entry.has_reference)
        fit_chk.toggled.connect(lambda _c, r=row: self._on_row_widget_changed(r))
        fit_chk_lay.addWidget(fit_chk)
        self.table.setCellWidget(row, COL_FIT_SHIFT, fit_chk_w)

        # Col 8: ± Bound
        bnd_edit = QLineEdit(entry.max_shift_text)
        bnd_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bnd_edit.setPlaceholderText("auto")
        bnd_edit.setEnabled(entry.has_reference and bool(entry.fit_shift))
        bnd_edit.editingFinished.connect(lambda r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_SHIFT_BND, bnd_edit)

        # Col 9: Sign (when unpinned)
        sign_combo = QComboBox()
        sign_combo.addItem("Unconstrained", userData=0)
        sign_combo.addItem("Non-neg (≥ 0)", userData=1)
        sign_combo.addItem("Non-pos (≤ 0)", userData=-1)
        sign_combo.setCurrentIndex(max(0, sign_combo.findData(int(entry.sign_constraint))))
        sign_combo.setEnabled(not entry.has_reference)
        sign_combo.currentIndexChanged.connect(lambda _i, r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_SIGN, sign_combo)

        # Col 10: Zero Windows (when unpinned)
        zw_edit = QLineEdit(entry.zero_windows_text)
        zw_edit.setPlaceholderText("e.g. 400-430; 700-750")
        zw_edit.setEnabled(not entry.has_reference)
        zw_edit.editingFinished.connect(lambda r=row: self._on_row_widget_changed(r))
        self.table.setCellWidget(row, COL_ZERO_WIN, zw_edit)

    def _read_row_to_entry(self, row: int, *, strict: bool = False) -> None:
        ctx = self._current_context()
        if not (0 <= row < len(ctx.entries)):
            return
        entry = ctx.entries[row]

        sc_combo = self.table.cellWidget(row, COL_SCALE_MODE)
        sc_edit = self.table.cellWidget(row, COL_SCALE_VAL)
        kind_combo = self.table.cellWidget(row, COL_KIND)
        warp_combo = self.table.cellWidget(row, COL_WARP)
        sh_edit = self.table.cellWidget(row, COL_SHIFT)
        fit_chk_w = self.table.cellWidget(row, COL_FIT_SHIFT)
        bnd_edit = self.table.cellWidget(row, COL_SHIFT_BND)
        sign_combo = self.table.cellWidget(row, COL_SIGN)
        zw_edit = self.table.cellWidget(row, COL_ZERO_WIN)

        if isinstance(sc_combo, QComboBox):
            entry.scale_mode = str(sc_combo.currentData() or "free")
        if isinstance(sc_edit, QLineEdit):
            txt = sc_edit.text().strip()
            try:
                entry.fixed_scale = float(txt) if txt else 1.0
            except ValueError as exc:
                if strict and entry.has_reference and entry.scale_mode == "fixed":
                    raise ValueError(
                        f"Species {ctx.species_labels[row]}: invalid fixed scale {txt!r}"
                    ) from exc
        if isinstance(kind_combo, QComboBox):
            entry.ref_kind = str(kind_combo.currentData() or "difference")
        if isinstance(warp_combo, QComboBox):
            entry.warp_mode = str(warp_combo.currentData() or "constant")
        if isinstance(sh_edit, QLineEdit):
            entry.shift_text = sh_edit.text().strip() or "0"
            if strict and entry.has_reference:
                parse_shift_text(entry.shift_text, entry.warp_mode)
        if fit_chk_w is not None:
            chk = fit_chk_w.findChild(QCheckBox)
            if chk is not None:
                entry.fit_shift = bool(chk.isChecked())
        if isinstance(bnd_edit, QLineEdit):
            entry.max_shift_text = bnd_edit.text().strip()
            if strict and entry.has_reference and entry.fit_shift:
                init_sh = parse_shift_text(entry.shift_text, entry.warp_mode)
                parse_max_shift_bounds(entry.max_shift_text, init_sh)
        if isinstance(sign_combo, QComboBox):
            entry.sign_constraint = int(sign_combo.currentData() or 0)
        if isinstance(zw_edit, QLineEdit):
            entry.zero_windows_text = zw_edit.text().strip()
            if strict and not entry.has_reference:
                parse_zero_windows_text(entry.zero_windows_text)

        if isinstance(sc_edit, QLineEdit):
            sc_edit.setEnabled(entry.has_reference and entry.scale_mode == "fixed")
        if isinstance(bnd_edit, QLineEdit):
            bnd_edit.setEnabled(entry.has_reference and entry.fit_shift)

    def _on_row_widget_changed(self, row: int) -> None:
        if self._syncing_table:
            return
        self._read_row_to_entry(row, strict=False)
        self._refresh_preview()

    def _on_share_warp_toggled(self, checked: bool) -> None:
        if self._syncing_table:
            return
        ctx = self._current_context()
        ctx.share_warp = bool(checked)
        self.apply_gs_warp_chk.setEnabled(bool(checked))

    def _on_apply_gs_toggled(self, checked: bool) -> None:
        if self._syncing_table:
            return
        self._current_context().apply_warp_to_gs = bool(checked)

    def _on_dataset_switched(self, combo_idx: int) -> None:
        if self._syncing_table or combo_idx < 0:
            return
        for r in range(self.table.rowCount()):
            self._read_row_to_entry(r, strict=False)
        new_idx = int(self.ds_combo.currentData() or 0)
        self._load_context_to_ui(new_idx)

    # ------------------------------------------------------------------ #
    #                         Reference Loaders                          #
    # ------------------------------------------------------------------ #
    def _attach_file(self, row: int, path: str | Path | None = None) -> None:
        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Select Reference Spectrum",
                self._last_dir,
                "Text / Data files (*.txt *.dat *.csv *.tsv *.asc);;All files (*)",
            )
            if not chosen:
                return
            path = chosen
            self._last_dir = str(Path(path).parent)
        try:
            x_raw, y_raw = load_reference_spectrum(path)
        except Exception as exc:
            QMessageBox.warning(self, "Load reference spectrum failed", str(exc))
            return

        ctx = self._current_context()
        entry = ctx.entries[row]
        entry.ref_x = np.asarray(x_raw, dtype=float)
        entry.ref_y = np.asarray(y_raw, dtype=float)
        entry.ref_label = Path(path).stem
        entry.source_path = str(path)
        self._syncing_table = True
        try:
            self._populate_row(row, ctx.species_labels[row], entry)
        finally:
            self._syncing_table = False
        self._refresh_preview()

    def _attach_prfit(self, row: int, path: str | Path | None = None) -> None:
        from ..io.session import load_fit

        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Select Saved Fit Session (.prfit)",
                self._last_dir,
                "PyRATE-TA fit session (*.prfit);;All files (*)",
            )
            if not chosen:
                return
            path = chosen
            self._last_dir = str(Path(path).parent)
        try:
            loaded = load_fit(path)
            ds_idx: int | None = None
            if hasattr(loaded, "datasets"):
                mode = str(getattr(loaded, "spectra_mode", "independent"))
                if mode != "shared" or getattr(loaded, "S", None) is None:
                    ds_labels = [
                        f"[{i + 1}] {lbl}"
                        for i, lbl in enumerate(
                            getattr(loaded, "labels", [f"dataset_{j + 1}" for j in range(len(loaded.datasets))])
                        )
                    ]
                    picked_ds, ok = QInputDialog.getItem(
                        self,
                        "Select Dataset from Joint Session",
                        "Dataset:",
                        ds_labels,
                        0,
                        False,
                    )
                    if not ok:
                        return
                    ds_idx = ds_labels.index(picked_ds)
                sp_labels = list(loaded.species_labels())[: loaded.n_kinetic]
            else:
                sp_labels = list(loaded.species_labels())[: loaded.n_kinetic]

            if not sp_labels:
                raise ValueError("Selected session contains no species spectra.")
            if len(sp_labels) == 1:
                sp_choice = sp_labels[0]
            else:
                sp_choice, ok = QInputDialog.getItem(
                    self,
                    "Select Species Spectrum",
                    "Species:",
                    sp_labels,
                    0,
                    False,
                )
                if not ok:
                    return
            x_ext, y_ext = extract_species_spectrum(loaded, sp_choice, dataset_index=ds_idx)
        except Exception as exc:
            QMessageBox.warning(self, "Extract species spectrum failed", str(exc))
            return

        ctx = self._current_context()
        entry = ctx.entries[row]
        entry.ref_x = x_ext
        entry.ref_y = y_ext
        entry.ref_label = f"{Path(path).stem}:{sp_choice}"
        entry.source_path = None
        self._syncing_table = True
        try:
            self._populate_row(row, ctx.species_labels[row], entry)
        finally:
            self._syncing_table = False
        self._refresh_preview()

    def _clear_reference(self, row: int) -> None:
        ctx = self._current_context()
        entry = ctx.entries[row]
        entry.ref_x = None
        entry.ref_y = None
        entry.ref_label = None
        entry.source_path = None
        entry.shift_text = "0"
        entry.fit_shift = False
        entry.max_shift_text = ""
        self._syncing_table = True
        try:
            self._populate_row(row, ctx.species_labels[row], entry)
        finally:
            self._syncing_table = False
        self._refresh_preview()

    def _clear_current_context(self) -> None:
        ctx = self._current_context()
        ctx.entries = [SpeciesConstraintEntry() for _ in ctx.species_labels]
        ctx.share_warp = False
        ctx.apply_warp_to_gs = True
        self._load_context_to_ui(self._cur_ctx_idx)

    # ------------------------------------------------------------------ #
    #                           Live Preview                             #
    # ------------------------------------------------------------------ #
    def _refresh_preview(self) -> None:
        fig = self.preview_plot.figure
        fig.clear()
        ax = fig.add_subplot(111)
        ctx = self._current_context()
        probe = ctx.probe

        has_any = False
        colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]

        if probe is not None and probe.size >= 2:
            p_sorted = np.sort(probe)
            p_lo, p_hi = float(p_sorted[0]), float(p_sorted[-1])
            if ctx.probe_range is not None:
                r_lo, r_hi = sorted((float(ctx.probe_range[0]), float(ctx.probe_range[1])))
                p_eval = p_sorted[(p_sorted >= r_lo) & (p_sorted <= r_hi)]
                if p_eval.size < 2:
                    p_eval = p_sorted
                ax.axvline(r_lo, color="#94a3b8", linestyle="--", linewidth=1.0)
                ax.axvline(r_hi, color="#94a3b8", linestyle="--", linewidth=1.0)
            else:
                p_eval = p_sorted

            for idx, entry in enumerate(ctx.entries):
                col = colors[idx % len(colors)]
                sp_lbl = ctx.species_labels[idx]
                if entry.has_reference and entry.ref_x is not None and entry.ref_y is not None:
                    try:
                        c = parse_shift_text(entry.shift_text, entry.warp_mode)
                        x_ref = warp_probe_coordinates(p_eval, entry.warp_mode, c)
                        y_eval = evaluate_reference_pchip(
                            entry.ref_x,
                            entry.ref_y,
                            x_ref,
                            clip_non_negative=(entry.ref_kind == "absorption"),
                        )
                        if entry.scale_mode == "fixed":
                            y_eval = y_eval * float(entry.fixed_scale)
                        lbl = f"{sp_lbl}: {entry.ref_label or 'ref'}"
                        ax.plot(p_eval, y_eval, color=col, linewidth=1.6, label=lbl)
                        has_any = True
                    except Exception:
                        pass
                elif entry.zero_windows_text.strip():
                    try:
                        wins = parse_zero_windows_text(entry.zero_windows_text)
                        for j, (w_lo, w_hi) in enumerate(wins):
                            ax.axvspan(
                                w_lo,
                                w_hi,
                                color=col,
                                alpha=0.14,
                                label=(f"{sp_lbl}: zero window" if j == 0 else None),
                            )
                            has_any = True
                    except Exception:
                        pass

            ax.axhline(0.0, color="#64748b", linewidth=0.7, alpha=0.6)
            ax.set_xlim(p_lo, p_hi)
            u_str = f" ({ctx.probe_unit})" if ctx.probe_unit else ""
            ax.set_xlabel(f"Probe{u_str}", fontsize=9)
            ax.set_ylabel("Amplitude", fontsize=9)
        else:
            ax.text(
                0.5,
                0.5,
                "Load a dataset to preview probe overlap, warps, and zero windows.",
                ha="center",
                va="center",
                fontsize=9,
                transform=ax.transAxes,
            )

        if has_any:
            ax.legend(loc="best", fontsize=8, frameon=True)
        elif probe is not None and probe.size >= 2:
            ax.text(
                0.5,
                0.5,
                "Attach a reference spectrum or define zero windows above to preview.",
                ha="center",
                va="center",
                fontsize=9,
                color="#64748b",
                transform=ax.transAxes,
            )

        ax.set_title(f"Spectral Constraints Preview — {ctx.label}", fontsize=9.5, fontweight="bold", pad=6)
        try:
            from pymorgan.gui.theme import is_dark_palette, style_figure

            style_figure(fig, is_dark_palette())
        except Exception:
            pass
        try:
            fig.set_layout_engine(None)
        except Exception:
            pass
        fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.27)
        self.preview_plot.canvas.draw_idle()

    # ------------------------------------------------------------------ #
    #                             Validation                             #
    # ------------------------------------------------------------------ #
    def _on_accept(self) -> None:
        try:
            for r in range(self.table.rowCount()):
                self._read_row_to_entry(r, strict=True)
            for ctx in self._contexts:
                kw = entries_to_engine_kwargs(
                    ctx.entries,
                    ctx.species_labels,
                    share_warp=ctx.share_warp,
                    apply_warp_to_gs=ctx.apply_warp_to_gs,
                )
                if ctx.probe is not None and (kw["fixed_spectra"] or kw["zero_windows"]):
                    from ..fit.spectral_constraints import resolve_spectral_constraints

                    p_eval = ctx.probe
                    if ctx.probe_range is not None:
                        r_lo, r_hi = sorted((float(ctx.probe_range[0]), float(ctx.probe_range[1])))
                        sub = p_eval[(p_eval >= r_lo) & (p_eval <= r_hi)]
                        if sub.size >= 2:
                            p_eval = sub
                    resolve_spectral_constraints(
                        species_labels=ctx.species_labels,
                        target_probe=p_eval,
                        fixed_spectra=kw["fixed_spectra"],
                        zero_windows=kw["zero_windows"],
                        sign_mask=kw["sign_mask"],
                    )
        except Exception as exc:
            QMessageBox.warning(self, "Invalid spectral constraints", str(exc))
            return
        self.accept()
