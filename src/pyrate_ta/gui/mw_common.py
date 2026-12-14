"""Shared constants and small helpers for the main-window modules.

Deliberately thin: everything PyMORGAN already defines (the data-type display
names, the combo helpers, the log-safe limit setter) is imported from
:mod:`pymorgan.gui.mw_common` and re-exported here, so PyRATE-TA has one import
site without owning a second copy. Only the PyRATE-TA-specific pieces -- which
widget groups are gated on a loaded dataset, the render debounce, the button
palette -- live here.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyqt6")

# Re-exported from PyMORGAN: never reimplemented here.
from pymorgan.gui.mw_common import (  # noqa: F401
    DATA_TYPE_DISPLAY_NAMES,
    _safe_set_limits,
    get_combo_datatype,
    populate_datatype_combo,
    set_combo_datatype,
)

# Coalescing window for embedded-contour re-renders (slider drags, spin boxes).
_RENDER_DEBOUNCE_MS = 60

# Panels on the main window hidden until data is loaded.
_DATASET_PANELS = [
    "ModelSelectionGroup",
    "ComponentsGroup",
    "IRFandtimezeroPanel",
    "FitControlGroup",
    "FitOptionsGroup",
    "PlotArea",
    "PP_PlotsandcutsPanel",
    "PC_box",
]

# Shown only while a dataset is loaded.
_DATASET_WIDGETS = [
    "PlotArea",
    "PC_box",
    "PP_PlotsandcutsPanel",
    "FitControlGroup",
]


# Enabled only while a dataset is loaded (they stay visible, greyed out).
_DATASET_ENABLED_WIDGETS = [
    "ClearDataButton",
    "ModelSelectionGroup",
    "ComponentsGroup",
    "RateFitTable",
    "AddComponentButton",
    "RemoveComponentButton",
    "SpectralConstraintsButton",
    "GaussianIRFCheckBox",
    "CoherentArtifactCheckBox",
    "IRFandtimezeroPanel",
    "FitOptionsGroup",
    "NoiseLoadedLamp",
    "PreviewButton",
    "FITDATAButton",
    "RestrictFitCheckBox",
    "ExtraPlotsAfterFit_CheckBox",
    "ShowSchemeButton",
    "LDAGroup",
    "LDASolverGroup",
    "RunLDAButton",
    "LDACitationsButton",
    "LDAPeaksCheckBox",
    "LDADynamicalContentCheckBox",
    "LDAConstantOffsetCheckBox",
    "LDAPenaliseOffsetCheckBox",
    "LDARestrictFitCheckBox",
    "LDAShowDataButton",
    "LDAInvertSignCheckBox",
    "LDACropTauCheckBox",
    "PlotSteadyStateCheckBox",
    "PP_IncludeSS_CheckBox",
    "PP_LoadSSabs_btn",
    "PP_LoadSSem_btn",
]


# Enabled only once there is a fit result: they show something a fit produced.
# One list, used by the gating, the post-fit enabling and the reset, so the
# three cannot drift apart.
_FIT_ONLY_WIDGETS = [
    "ShowFitButton",
    "ShowResidualsButton",
    "CopyTaus_button",
    "ResetFitButton",
    "PlotSpeciesSpectraButton",
    "PlotConcProfileButton",
    "ExportSpeciesButton",
    "ExportConcButton",
    "ExportSurfacesButton",
    "ExportAllButton",
    "actionExportSpectra",
    "actionExportConcentrations",
    "actionExportSurfaces",
    "actionExportFitResults",
    "actionExportFitZip",
]

# Enabled only once there is an LDA result (run, or reopened from a .prlda session -- no dataset needed): they plot or export the solved map.
_LDA_ONLY_WIDGETS = [
    "LDAShowFitButton",
    "LDAShowResidualsButton",
    "PlotLDAMapButton",
    "PlotLCurveButton",
    "PlotLDASliceButton",
    "PlotLDAOffsetButton",
    "PlotLDATrioButton",
    "SaveLDAMapPDATButton",
    "SaveLDASessionButton",
    "ExportLDAResultsButton",
]

# Buttons whose feature is not implemented yet: disabled, with the reason in the
# tooltip rather than silently doing nothing.

_UNIMPLEMENTED = {
    "ODEdefinedButton": "ODE-defined models - not implemented yet",
}

# Descriptive tooltips for the buttons that do work.
_TOOLTIPS = {
    "FITDATAButton": "Fit the model to the data (restricted to the display window if ticked)",
    "PreviewButton": "Evaluate the model at the parameters as typed, without optimising",
    "CoherentArtifactCheckBox": (
        "Fit the coherent artefact with the IRF and its first two derivatives"
    ),
    "ExtraPlotsAfterFit_CheckBox": (
        "Automatically open the 3-column Data+Fit+Residuals contour plot after a fit"
    ),
    "ResetFitButton": "Discard the fit and go back to the data view",
    "CopyTaus_button": "Copy the fitted lifetimes and uncertainties to the clipboard",
    "DefinemodelButton": "Write the kinetic scheme (K-matrix editor) and see its graph",
    "ShowSchemeButton": "Draw the kinetic scheme of the current model, with the rate symbols",
    "PlotSpeciesSpectraButton": "Open the fitted species spectra in their own window",
    "PlotConcProfileButton": "Open the concentration profiles C(t) of the fitted model",
    "ExportSpeciesButton": (
        "Export fitted DAS/EAS/SAS spectra to CSV (includes pure-positive _abs columns when "
        "GSB/SE recovery is ticked) and write a companion .txt fit summary"
    ),
    "ExportConcButton": (
        "Export fitted concentration profiles C(t) to CSV and write a companion .txt fit summary"
    ),
    "ExportSurfacesButton": (
        "Export Data, Fit, and Residual 2D surfaces (CSV, TSV, or PDAT) plus companion .txt summary"
    ),
    "ExportAllButton": (
        "Export DAS/EAS/SAS, concentrations, Data/Fit/Residual surfaces, and .txt summary "
        "into a folder or a single .zip file"
    ),
    "actionExportSpectra": (
        "Export fitted DAS/EAS/SAS spectra to CSV and write a companion .txt fit summary"
    ),
    "actionExportConcentrations": (
        "Export fitted concentration profiles C(t) to CSV and write a companion .txt fit summary"
    ),
    "actionExportSurfaces": (
        "Export Data, Fit, and Residual 2D surfaces (CSV, TSV, or PDAT) plus companion .txt summary"
    ),
    "actionExportFitResults": (
        "Export DAS/EAS/SAS, concentrations, Data/Fit/Residual surfaces, and .txt summary "
        "into a folder or single .zip file"
    ),
    "actionExportFitZip": (
        "Save DAS/EAS/SAS, concentrations, Data/Fit/Residual surfaces, and .txt summary "
        "into a single .zip archive"
    ),
    "LoadPDATButton": "Load a 1-D transient dataset (PyMORGAN loader registry)",
    "ClearDataButton": "Unload the dataset and clear every plot",
    "AddComponentButton": "Add a kinetic component to the model",
    "RemoveComponentButton": "Remove the last kinetic component",
    "SpectralConstraintsButton": (
        "Pin component spectra to known reference spectra, fit probe-axis calibration "
        "shifts/warps, or apply sign and zero-absorption window constraints"
    ),
    "ParallelButton": "Independent parallel decays -> DAS",
    "SequentialButton": "Sequential A->B->C scheme -> EAS",
    "TargetButton": "General K-matrix with branching -> SAS",
    "PP_ContourplotButton": "Open the delay-vs-probe contour in its own window",
    "PP_PlotKineticsButton": "Plot kinetic traces at selected probe positions",
    "PP_SurfaceplotButton": "Open a 3D surface plot of the dataset",
    "PP_PlotTrSpectraButton": "Plot transient spectra at selected delays",
    "PP_IncludeResiduals": "Include a linked residuals panel below kinetic trace plots",
    "PP_InteractivemodeSwitch": (
        "Pick kinetic / spectral cut positions interactively by clicking on the 2D contour map "
        "(left-click adds, right-click removes, Enter plots, Esc cancels)"
    ),
    "PP_SavetracesSwitch": "Save extracted cut traces to disk as text/data files",
    "PC_restore": "Restore the default axis limits and colour scale",
    "RunLDAButton": "Solve Lifetime Density Analysis across the grid",
    "LDAShowDataButton": "Show experimental dataset contour in main explorer",
    "LDAShowFitButton": "Show reconstructed LDA fit surface in main explorer",
    "LDAShowResidualsButton": "Show LDA residual matrix in main explorer",
    "PlotLDAMapButton": "Open 2D contour map of lifetime distribution S(tau, lambda)",
    "PlotLCurveButton": "Open L-Curve plot with optimal corner alpha selection",
    "PlotLDASliceButton": "Plot 1D slice of lifetime distribution S(tau) at selected probe wavelength",
    "PlotLDAOffsetButton": "Plot fitted constant offset spectrum a0(lambda) (tau = inf)",
    "PlotLDATrioButton": "Open 3-column Data, Fit and Residuals contour comparison for LDA",
    "SaveLDAMapPDATButton": "Save fitted 2D lifetime density map S(tau, lambda) as a PyMORGAN PDAT dataset file",
    "SaveLDASessionButton": "Save the LDA result (map, scan, settings and provenance) as a .prlda session file",
    "LoadLDASessionButton": "Reopen a saved .prlda LDA session; all plots and exports work on it",
    "ExportLDAResultsButton": "Export map (PDAT), lifetime profile and regularisation scan (CSV), a summary report and the session",
    "LDAPointsPerDecadeSpinBox": "Points per decade on the logarithmic lifetime grid (default 20); grid size follows from the τ range",
    "LDAPenaltyCombo": "Regularisation penalty method: 2nd derivative D2 (smoothness), 1st derivative D1, or Ridge (L=I)",
    "LDAAlphaCombo": "Selection method for the regularisation strength. Tikhonov (alpha): L-Curve Corner, GCV Minimum, Morozov or Manual. Max. entropy (lambda): chi-squared = N (default), Bayesian, L-Curve Corner, GCV Minimum or Manual",
    "LDARegulariserCombo": "Regulariser: Tikhonov (linear penalty) or sign-unrestricted maximum entropy with one regularisation strength shared by all probes",
    "LDANEFDoubleSpinBox": "Nonlinearity enhancement factor of the MaxEnt prior M0 x 10^-NEF: 0 for broad lifetime distributions, 2-5 for narrow bands (needs a dense lifetime grid)",
    "LDAAverageLambdaCheckBox": "MaxEnt with Bayesian strength only: average the lifetime maps over the posterior of lambda (Bryan 1990) instead of using its mode",
    "LDAAlphaValueDoubleSpinBox": "Manual regularisation parameter alpha value (used when Alpha method is Manual)",
    "LDATauMinDoubleSpinBox": "Minimum lifetime in grid (in dataset time units, 0 / auto: min(t)/2)",
    "LDATauMaxDoubleSpinBox": "Maximum lifetime in grid (in dataset time units, 0 / auto: 5*max(t))",
    "LDACoherentArtifactCheckBox": "Include IRF Gaussian and its first two derivatives at t0 to absorb cross-phase modulation / solvent artefact",
    "LDASVDFilterSpinBox": "Pre-filter raw dataset using top K SVD singular components to suppress probe noise (0 = Off)",
    "LDANonNegativeCheckBox": "Enforce non-negative amplitudes S >= 0 via regularised Non-Negative Least Squares (NNLS)",
    "LDAConstantOffsetCheckBox": "Include a non-decaying constant offset spectrum a0(lambda) (tau = inf)",
    "LDAPenaliseOffsetCheckBox": "Regularise the constant offset spectrum a0(lambda) instead of solving it unpenalised",
    "LDABootstrapSpinBox": "Number of Monte Carlo bootstrap iterations for confidence intervals on integrated dynamics A(tau) (0 = Off)",
    "LDAPeaksCheckBox": "Automatically locate and annotate major lifetime peak centroids",
    "LDADynamicalContentCheckBox": (
        "Plot RMS dynamical content D_RMS(tau) = sqrt(<S^2>_lambda) instead of "
        "mean absolute magnitude <|S|>_lambda in the 2D map side panel"
    ),
    "LDAInvertSignCheckBox": "Flip the colour sign convention of the 2D lifetime density map (-S)",
    "LDACropTauCheckBox": "Crop the plotted tau axis to the fitted delay span [min(t), max(t)]",
    "LDARestrictFitCheckBox": "Fit only the delay/probe window currently displayed",
    "LDACitationsButton": "Show literature citations for the selected LDA algorithms",
    "GSBRecoveryCheckBox": "Overlay ground-state bleach recovery spectrum (-1 * GS) on species spectra",
    "PlotSteadyStateCheckBox": (
        "Overlay steady-state absorption and emission spectra as shaded areas on species spectra (EAS/DAS/SAS)"
    ),
    "PP_IncludeSS_CheckBox": (
        "Include steady-state absorption and emission spectra in transient spectral cuts and EAS/SAS/DAS plots"
    ),
    "PP_ShowSSbutton": "Plot loaded steady-state absorption and/or emission spectra in a new window",
    "PP_ClearSSbutton": "Clear all loaded steady-state reference spectra",
    "PP_LoadSSabs_btn": "Load a steady-state absorption spectrum file",
    "PP_LoadSSem_btn": "Load a steady-state emission spectrum file",
    "actionExportPythonScript": (
        "Generate a standalone Python script reproducing preprocessing, fitting or LDA, and plots"
    ),
    "actionCopyPythonScript": (
        "Copy a standalone Python script reproducing the active fit or LDA to the clipboard"
    ),
    "JointFitButton": (
        "Open the Joint Multi-Dataset Global & Target Fitting workspace"
    ),
    "actionJointFit": (
        "Open the Joint Multi-Dataset Global & Target Fitting workspace (Ctrl+J)"
    ),
}

# Non-linear least-squares algorithms offered in the FitMethod combo, in the
# order they appear -- the first is the default. The strings are
# ``scipy.optimize.least_squares`` method names.
#
# Trust Region Reflective first because it is the only one of the three that is
# both bounded and robust for this problem: lifetimes are bounded below by zero,
# and MINPACK's Levenberg-Marquardt (scipy's "lm") cannot honour bounds at all,
# so it is refused rather than silently ignoring them.
FIT_METHODS: dict[str, str] = {
    "Trust Region Reflective": "trf",
    "Dogbox": "dogbox",
    "Levenberg-Marquardt (unbounded only)": "lm",
}

# --------------------------------------------------------------------------- #
#                             Button aesthetics                               #
# --------------------------------------------------------------------------- #
# Greyed-out look for disabled buttons, matching PyMORGAN's.
_DISABLED_LIGHT_BG, _DISABLED_LIGHT_FG, _DISABLED_LIGHT_BORDER = "#ececec", "#9a9a9a", "#d4d4d4"
_DISABLED_DARK_BG, _DISABLED_DARK_FG, _DISABLED_DARK_BORDER = "#3a3a3a", "#7a7a7a", "#4a4a4a"

# Named palettes, as (light bg, light text, light border, light hover,
# dark bg, dark text, dark border, dark hover). The plot-button colours are the
# same ones PyMORGAN uses for the equivalent action, so a contour button looks
# like a contour button in both applications.
_PALETTES: dict[str, tuple[str, ...]] = {
    "contour": (
        "#d6eaf8",
        "#1b4f72",
        "#aed6f1",
        "#aed6f1",
        "#1e293b",
        "#38bdf8",
        "#0284c7",
        "#0369a1",
    ),
    "kinetics": (
        "#d5f5e3",
        "#196f3d",
        "#abebc6",
        "#abebc6",
        "#064e3b",
        "#6ee7b7",
        "#059669",
        "#047857",
    ),
    "surface": (
        "#fadbd8",
        "#78281f",
        "#f5b7b1",
        "#f5b7b1",
        "#450a0a",
        "#fca5a5",
        "#dc2626",
        "#b91c1c",
    ),
    "spectra": (
        "#ebf5fb",
        "#21618c",
        "#aed6f1",
        "#aed6f1",
        "#172554",
        "#93c5fd",
        "#3b82f6",
        "#1d4ed8",
    ),
    "load": (
        "#e6f4f1",
        "#115e59",
        "#99f6e4",
        "#ccfbf1",
        "#134e4a",
        "#5eead4",
        "#14b8a6",
        "#0f766e",
    ),
    "joint": (
        "#ede9fe",
        "#5b21b6",
        "#c4b5fd",
        "#ddd6fe",
        "#5b3a8c",
        "#f5f3ff",
        "#c084fc",
        "#6d48a6",
    ),
    "clear": (
        "#fadbd8",
        "#78281f",
        "#f5b7b1",
        "#f5b7b1",
        "#450a0a",
        "#fca5a5",
        "#dc2626",
        "#b91c1c",
    ),
    # One colour per model family, so the selected scheme is recognisable at a
    # glance: violet for parallel (DAS), teal for sequential (EAS), amber for
    # target (SAS).
    "model_parallel": (
        "#ede9fe",
        "#5b21b6",
        "#ddd6fe",
        "#ddd6fe",
        "#2e1065",
        "#c4b5fd",
        "#7c3aed",
        "#6d28d9",
    ),
    "model_sequential": (
        "#ccfbf1",
        "#0f766e",
        "#99f6e4",
        "#99f6e4",
        "#134e4a",
        "#5eead4",
        "#14b8a6",
        "#0f766e",
    ),
    "model_target": (
        "#fef3c7",
        "#92400e",
        "#fde68a",
        "#fde68a",
        "#451a03",
        "#fcd34d",
        "#d97706",
        "#b45309",
    ),
    "model_other": (
        "#f1f5f9",
        "#334155",
        "#cbd5e1",
        "#e2e8f0",
        "#334155",
        "#e2e8f0",
        "#64748b",
        "#475569",
    ),
    "add": ("#d1fae5", "#065f46", "#a7f3d0", "#a7f3d0", "#064e3b", "#34d399", "#10b981", "#059669"),
    "remove": (
        "#ffe4e6",
        "#9f1239",
        "#fecdd3",
        "#fecdd3",
        "#4c0519",
        "#fda4af",
        "#f43f5e",
        "#e11d48",
    ),
    "preview": (
        "#fdebd0",
        "#7e5109",
        "#f9e79f",
        "#f9e79f",
        "#451a03",
        "#fde047",
        "#ca8a04",
        "#a16207",
    ),
    "fit": ("#dbeafe", "#1e3a8a", "#93c5fd", "#bfdbfe", "#0b3b8f", "#bfdbfe", "#2563eb", "#1d4ed8"),
    "ss_abs": (
        "#eff6ff",
        "#1d4ed8",
        "#bfdbfe",
        "#dbeafe",
        "#172554",
        "#60a5fa",
        "#2563eb",
        "#1e40af",
    ),
    "ss_em": (
        "#fef2f2",
        "#b91c1c",
        "#fecaca",
        "#fee2e2",
        "#450a0a",
        "#f87171",
        "#dc2626",
        "#991b1b",
    ),
    "neutral": (
        "#f1f5f9",
        "#334155",
        "#cbd5e1",
        "#e2e8f0",
        "#334155",
        "#e2e8f0",
        "#64748b",
        "#475569",
    ),
    "lda_run": (
        "#2563eb",
        "#ffffff",
        "#1d4ed8",
        "#1d4ed8",
        "#1d4ed8",
        "#ffffff",
        "#60a5fa",
        "#2563eb",
    ),
    "io_save": (
        "#ecfeff",
        "#155e75",
        "#a5f3fc",
        "#cffafe",
        "#16303c",
        "#99d5e3",
        "#2d6a7f",
        "#1d4352",
    ),
    "dull": (
        "#eceef0",
        "#52525b",
        "#cfd4d9",
        "#dfe3e6",
        "#27272a",
        "#a1a1aa",
        "#3f3f46",
        "#323238",
    ),
}

# Which palette each button uses. Anything unmapped falls back to "neutral".
# Semantic Hierarchy: primary actions (fit/preview), constructive/destructive
# actions (load/add vs clear/remove), and active checkable toggles carry colour;
# secondary plot, export, and utility buttons in the left panel use calm neutral
# slate, while the right-hand "Additional Plots and cuts" panel preserves
# PyMORGAN's 4-colour coding.
_BUTTON_PALETTES: dict[str, str] = {
    "LoadPDATButton": "load",
    "ClearDataButton": "clear",
    "JointFitButton": "joint",
    # One colour per model family when checked (neutral slate when unchecked).
    "ParallelButton": "model_parallel",
    "SequentialButton": "model_sequential",
    "TargetButton": "model_target",
    "ODEdefinedButton": "model_other",
    "DefinemodelButton": "neutral",
    "ShowSchemeButton": "neutral",
    # View toggle buttons light up with the fit accent when checked.
    "ShowDataButton": "fit",
    "ShowFitButton": "fit",
    "ShowResidualsButton": "fit",
    # Secondary post-fit figures and exports in the left column stay calm neutral slate.
    "PlotSpeciesSpectraButton": "neutral",
    "PlotConcProfileButton": "neutral",
    "ExportSpeciesButton": "neutral",
    "ExportConcButton": "neutral",
    "ExportSurfacesButton": "neutral",
    "ExportAllButton": "neutral",
    "CopyTaus_button": "neutral",
    "AddComponentButton": "add",
    "RemoveComponentButton": "remove",
    "SpectralConstraintsButton": "neutral",
    "PreviewButton": "preview",
    "FITDATAButton": "fit",
    "ResetFitButton": "clear",
    # Right-hand panel keeps PyMORGAN's 4-colour coding.
    "PP_ContourplotButton": "contour",
    "PP_PlotKineticsButton": "kinetics",
    "PP_SurfaceplotButton": "surface",
    "PP_PlotTrSpectraButton": "spectra",
    "PP_ShowSSbutton": "neutral",
    "PP_ClearSSbutton": "remove",
    "PP_LoadSSabs_btn": "ss_abs",
    "PP_LoadSSem_btn": "ss_em",
    # LDA tab buttons: prominent primary CTA, colour-coded plots/I/O, dull utilities.
    "LDAShowDataButton": "fit",
    "LDAShowFitButton": "fit",
    "LDAShowResidualsButton": "fit",
    "RunLDAButton": "lda_run",
    "PlotLDAMapButton": "contour",
    "PlotLCurveButton": "model_parallel",
    "PlotLDASliceButton": "kinetics",
    "PlotLDAOffsetButton": "spectra",
    "PlotLDATrioButton": "preview",
    "SaveLDAMapPDATButton": "io_save",
    "SaveLDASessionButton": "io_save",
    "LoadLDASessionButton": "load",
    "ExportLDAResultsButton": "io_save",
    "LDACitationsButton": "dull",
}

# The primary action buttons are set one step larger.
_BUTTON_FONT_SIZES: dict[str, str] = {
    "FITDATAButton": "13px",
    "RunLDAButton": "13px",
}


def button_stylesheet(
    palette: str,
    dark: bool,
    font_size: str = "11px",
    *,
    checkable: bool = False,
) -> str:
    """Stylesheet for one button, in the light or dark variant of ``palette``.

    When ``checkable=True``, the resting (unchecked) state uses the neutral
    slate surface and only lights up with ``palette`` when ``:checked``,
    preventing groups of mutually exclusive toggle buttons from competing
    visually when inactive.

    A disabled button keeps its per-button colours unless the sheet says
    otherwise, so every sheet ends with a neutral grey ``:disabled`` rule that
    also kills the hover effect.
    """
    lbg, ltx, lbd, lhv, dbg, dtx, dbd, dhv = _PALETTES.get(palette, _PALETTES["neutral"])
    nlbg, nltx, nlbd, nlhv, _ndbg, _ndtx, _ndbd, _ndhv = _PALETTES["neutral"]
    if dark:
        bg, text, border, hover = dbg, dtx, dbd, dhv
        nbg, ntext, nborder, nhover = "#1e293b", "#94a3b8", "#334155", "#334155"
        dis_fg, dis_bg, dis_bd = _DISABLED_DARK_FG, _DISABLED_DARK_BG, _DISABLED_DARK_BORDER
    else:
        bg, text, border, hover = lbg, ltx, lbd, lhv
        nbg, ntext, nborder, nhover = nlbg, nltx, nlbd, nlhv
        dis_fg, dis_bg, dis_bd = _DISABLED_LIGHT_FG, _DISABLED_LIGHT_BG, _DISABLED_LIGHT_BORDER

    if checkable:
        return (
            f"QPushButton {{ font-weight: bold; font-size: {font_size}; color: {ntext};"
            f" background-color: {nbg}; border: 1px solid {nborder}; border-radius: 4px;"
            f" padding: 3px 6px; }}"
            f"QPushButton:hover:enabled {{ background-color: {nhover}; border-color: {ntext}; }}"
            f"QPushButton:pressed {{ background-color: {nborder}; }}"
            f"QPushButton:checked {{ color: {text}; background-color: {bg};"
            f" border: 2px solid {text if not dark else border}; }}"
            f"QPushButton:checked:hover:enabled {{ background-color: {hover};"
            f" border-color: {text}; }}"
            f"QPushButton:disabled {{ color: {dis_fg}; background-color: {dis_bg};"
            f" border: 1px solid {dis_bd}; }}"
        )

    return (
        f"QPushButton {{ font-weight: bold; font-size: {font_size}; color: {text};"
        f" background-color: {bg}; border: 1px solid {border}; border-radius: 4px;"
        f" padding: 3px 6px; }}"
        f"QPushButton:hover:enabled {{ background-color: {hover}; border-color: {text}; }}"
        f"QPushButton:pressed {{ background-color: {border}; }}"
        f"QPushButton:checked {{ background-color: {hover}; border: 2px solid {text}; }}"
        f"QPushButton:disabled {{ color: {dis_fg}; background-color: {dis_bg};"
        f" border: 1px solid {dis_bd}; }}"
    )
