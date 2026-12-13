"""Static checks on ``main_window.ui``.

These run without a Qt runtime: the ``.ui`` file is parsed as XML and checked
for the widget names the Python layer binds to. The GUI wiring itself is tested
separately, in the Qt-dependent suite.
"""

from __future__ import annotations

import re
from pathlib import Path

import defusedxml.ElementTree as ET
import pytest

UI_FILE = Path(__file__).resolve().parents[1] / "src" / "pyrate_ta" / "gui" / "main_window.ui"


def _require_qt():
    """Skip when there is no Qt *runtime*, not merely no PyQt6 package.

    ``importorskip`` only skips on ``ModuleNotFoundError``; a machine with
    PyQt6 installed but no display libraries raises a plain ``ImportError``
    (``libEGL.so.1``), which would fail the test instead of skipping it.
    """
    try:
        import PyQt6.QtWidgets  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"Qt runtime not available: {exc}")


@pytest.fixture(scope="module")
def ui_names() -> set[str]:
    root = ET.parse(UI_FILE).getroot()
    names = {w.get("name") for w in root.iter("widget")}
    names |= {a.get("name") for a in root.iter("action")}
    return names


def test_ui_file_exists_and_parses():
    assert UI_FILE.is_file()
    root = ET.parse(UI_FILE).getroot()
    assert root.tag == "ui"


@pytest.mark.parametrize(
    "name",
    [
        "LoadPDATButton",
        "ClearDataButton",
        "DataLoadedLamp",
        "NoiseLoadedLamp",
        "ModelSelectionGroup",
        "ParallelButton",
        "SequentialButton",
        "TargetButton",
        "RateFitTable",
        "IRFtable",
        "GaussianIRFCheckBox",
        "AddComponentButton",
        "RemoveComponentButton",
        "FitMethod",
        "PlotArea",
        "PC_box",
        "PP_PlotsandcutsPanel",
        "PP_InteractivemodeSwitch",
        "LDADynamicalContentCheckBox",
        "LDARestrictFitCheckBox",
        "LDAConstantOffsetCheckBox",
        "LDAPenaliseOffsetCheckBox",
        "LDAShowDataButton",
        "LDAShowFitButton",
        "LDAShowResidualsButton",
        "PlotLDAOffsetButton",
        "PlotLDATrioButton",
        "LDAInvertSignCheckBox",
        "LDACropTauCheckBox",
        "actionOpen",
        "actionAbout",
    ],
)
def test_required_widget_present(ui_names, name):
    assert name in ui_names


def test_plot_controls_widgets_present(ui_names):
    """Every ``PC_*`` widget PyMORGAN's PlotControlsPanel binds to must exist.

    The panel is reused verbatim rather than reimplemented, so the contract is
    the set of object names in its ``_WIDGETS`` mapping.
    """
    _require_qt()
    from pymorgan.gui import plot_controls as pc

    required = set(pc._WIDGETS.values())
    assert required <= ui_names


def test_there_is_one_canvas_not_three():
    """The three panels share a figure, so there is a single toolbar."""
    root = ET.parse(UI_FILE).getroot()
    canvases = [w.get("name") for w in root.iter("widget") if w.get("class") == "WidgetPlot"]
    assert canvases == ["PlotArea"]


def test_the_panel_sits_in_the_free_cell_of_the_plot_grid():
    """The canvas spans the 3x3 grid; the panel occupies the bottom-right cell."""
    root = ET.parse(UI_FILE).getroot()
    grid = next(la for la in root.iter("layout") if la.get("name") == "plotsGrid")
    cells = {
        item.find("widget").get("name"): (
            item.get("row"),
            item.get("column"),
            item.get("rowspan"),
            item.get("colspan"),
        )
        for item in grid.findall("item")
    }
    assert cells["PlotArea"] == ("0", "0", "3", "3")
    assert cells["PP_PlotsandcutsPanel"][:2] == ("2", "2")


def test_promoted_widgets_come_from_pymorgan():
    """The custom widgets are PyMORGAN's; PyRATE-TA must not fork them."""
    text = UI_FILE.read_text(encoding="utf-8")
    headers = set(re.findall(r"<header>([^<]+)</header>", text))
    assert headers
    assert all(h.startswith("pymorgan.gui.") for h in headers), headers


def test_every_button_palette_exists():
    """A renamed palette would silently make buttons fall back to grey.

    That happened once: the model-family palettes were renamed and the mapping
    was left pointing at the old key, so all three buttons looked identical.
    """
    import re

    source = (UI_FILE.parent / "mw_common.py").read_text(encoding="utf-8")
    palettes = set(re.findall(r'^    "([a-z_]+)": \(', source, flags=re.M))
    mapping = source[source.index("_BUTTON_PALETTES") : source.index("_BUTTON_FONT_SIZES")]
    used = set(re.findall(r'": "([a-z_]+)",', mapping))
    assert used <= palettes, f"palette(s) missing: {sorted(used - palettes)}"


def test_the_model_families_have_distinct_colours():
    import re

    source = (UI_FILE.parent / "mw_common.py").read_text(encoding="utf-8")
    mapping = source[source.index("_BUTTON_PALETTES") : source.index("_BUTTON_FONT_SIZES")]
    chosen = dict(re.findall(r'"([A-Za-z_]+)": "([a-z_]+)",', mapping))
    families = [chosen[n] for n in ("ParallelButton", "SequentialButton", "TargetButton")]
    assert len(set(families)) == 3


def test_the_irf_table_uses_a_delta_row_and_lb_before_ub():
    """Bounds read as they do on a number line, and the width row is delta."""
    root = ET.parse(UI_FILE).getroot()
    tables = {w.get("name"): w for w in root.iter("widget") if w.get("class") == "QTableWidget"}

    for name in ("RateFitTable", "IRFtable"):
        headers = [c.find("property/string").text for c in tables[name].findall("column")]
        assert headers[1:] == ["LB", "UB", "Fix?"], (name, headers)

    rows = [r.find("property/string").text for r in tables["IRFtable"].findall("row")]
    assert rows == ["t0", "\u0394"]


def test_the_fit_controls_sit_in_the_left_column():
    """They were a strip above the plots; that height belongs to the figure."""
    root = ET.parse(UI_FILE).getroot()
    left = next(la for la in root.iter("layout") if la.get("name") == "leftColumn")
    names = {w.get("name") for w in left.iter("widget")}
    assert {"FitControlGroup", "FITDATAButton", "Chi2Value", "CopyTaus_button"} <= names

    right = next(la for la in root.iter("layout") if la.get("name") == "rightSide")
    assert "FitControlGroup" not in {w.get("name") for w in right.iter("widget")}


def test_there_is_no_format_selector(ui_names):
    """A fit needs a processed transient, so the format is not a choice.

    PDAT, with its .pdatn sibling picked up automatically -- a selector could
    only be set wrong. The two lamps say what was actually loaded instead.
    """
    assert "DataType_cbx" not in ui_names
    assert {"DataLoadedLamp", "NoiseLoadedLamp"} <= ui_names


def test_the_unimplemented_fit_options_button_is_gone(ui_names):
    """It opened nothing, and its settings live in the settings dialog."""
    assert "FitOptionsButton" not in ui_names


def test_the_artefact_checkbox_sits_with_the_irf(ui_names):
    """It is built *from* the IRF, so it belongs in that group, not elsewhere."""
    assert "CoherentArtifactCheckBox" in ui_names
    root = ET.parse(UI_FILE).getroot()
    group = next(w for w in root.iter("widget") if w.get("name") == "IRFandtimezeroPanel")
    names = {w.get("name") for w in group.iter("widget")}
    assert {"GaussianIRFCheckBox", "CoherentArtifactCheckBox", "IRFtable"} <= names


def test_the_settings_action_exists(ui_names):
    assert "actionSettings" in ui_names


def test_the_post_fit_plot_buttons_exist(ui_names):
    """The two figures a fit is read from, plus the scheme diagram."""
    assert {"PlotSpeciesSpectraButton", "PlotConcProfileButton", "ShowSchemeButton"} <= ui_names


def test_the_scheme_button_sits_next_to_define_model():
    """'Show kinetic graph' belongs with the model definition, not with the fit."""
    root = ET.parse(UI_FILE).getroot()
    group = next(w for w in root.iter("widget") if w.get("name") == "ModelSelectionGroup")
    names = {w.get("name") for w in group.iter("widget")}
    assert {"DefinemodelButton", "ShowSchemeButton"} <= names


def test_every_fit_only_widget_is_declared(ui_names):
    """The gating list and the layout must name the same widgets."""
    import re

    source = (UI_FILE.parent / "mw_common.py").read_text(encoding="utf-8")
    block = source[source.index("_FIT_ONLY_WIDGETS") : source.index("_UNIMPLEMENTED")]
    named = set(re.findall(r'"([A-Za-z_]+)"', block)) - {"_FIT_ONLY_WIDGETS"}
    assert named <= ui_names, sorted(named - ui_names)


def test_the_panel_margins_come_from_the_settings():
    """The embedded figure's margins are tuned, and tunable.

    Needs Qt only because the mixin lives beside the widgets; the method itself
    touches nothing but the figure, so a bare stub stands in for the window.
    """
    _require_qt()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import pyrate_ta as pr
    from pyrate_ta.gui.tabs.data import DataTabMixin

    class _Stub:
        _build_axes = DataTabMixin._build_axes
        _PANELS = DataTabMixin._PANELS

        def __init__(self, figure):
            self.PlotArea = type("W", (), {"figure": figure, "ax": None})()

    original = pr.get_settings()
    try:
        pr.update_settings(panel_left=0.2, panel_top=0.8)
        figure = plt.figure()
        stub = _Stub(figure)
        stub._build_axes()
        box = stub._axes["main"].get_subplotspec().get_gridspec()
        assert box.left == pytest.approx(0.2)
        assert box.top == pytest.approx(0.8)
    finally:
        pr.set_settings(original)
        plt.close("all")


def test_the_embedded_panels_keep_their_legend_inside():
    """PyMORGAN parks legends beside the axis; three panels sharing a figure cannot.

    The setting is honoured everywhere else -- only the placement is overridden,
    and only for the embedded panels.
    """
    _require_qt()
    import pymorgan as pm

    from pyrate_ta.gui.tabs.data import DataTabMixin

    original = pm.get_settings()
    try:
        pm.update_settings(legend_location="outside right")
        embedded = DataTabMixin.embedded_settings()
        assert embedded.legend_location == "best"
        # Everything else is passed through untouched.
        assert embedded.profile == original.profile
        assert embedded.label_digits == original.label_digits

        pm.update_settings(legend_location="lower left")
        assert DataTabMixin.embedded_settings().legend_location == "lower left"
    finally:
        pm.set_settings(original)


def test_the_window_fits_a_small_laptop_screen():
    """A 13-inch desktop is 1440x900 logical, less the menu bar and dock.

    Three things have to hold together: a default geometry that fits, minimums
    small enough that the window can actually be made that small, and the left
    column inside a scroll area so its controls are reachable when it cannot.
    """
    root = ET.parse(UI_FILE).getroot()
    rect = root.find("widget/property[@name='geometry']/rect")
    width = int(rect.find("width").text)
    height = int(rect.find("height").text)
    # The declared size is a *request*: it is clipped to the screen at start-up
    # (see ``_resize_within_screen``), so it only has to be sane, not tiny. The
    # window is taller than wide because the controls stack vertically.
    assert width <= 1400 and height <= 1000, (width, height)
    assert height > width * 0.7, "the window should not be short and wide"

    minimums = {
        w.get("name"): int(w.find("property[@name='minimumSize']/size/height").text)
        for w in root.iter("widget")
        if w.find("property[@name='minimumSize']/size") is not None
    }
    # The two that used to dominate the minimum height.
    assert minimums["PlotArea"] <= 360
    assert minimums["RateFitTable"] <= 110

    scrolls = [w for w in root.iter("widget") if w.get("class") == "QScrollArea"]
    assert [w.get("name") for w in scrolls] == ["leftScroll"]
    assert scrolls[0].find("property[@name='widgetResizable']/bool").text == "true"
    assert "leftPanel" in {w.get("name") for w in scrolls[0].iter("widget")}


def test_a_stored_geometry_is_clipped_to_the_screen():
    """A size saved on a large monitor must not reopen under the dock."""
    _require_qt()
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        available = window.screen().availableGeometry()
        size = window._resize_within_screen(9000, 9000)
        assert size.width() <= available.width()
        assert size.height() <= available.height()
    finally:
        window.close()
        del app


def test_the_plot_area_stretches_more_than_the_controls():
    root = ET.parse(UI_FILE).getroot()
    canvas = next(w for w in root.iter("widget") if w.get("name") == "PlotArea")
    policy = canvas.find("property[@name='sizePolicy']/sizepolicy")
    assert int(policy.find("verstretch").text) >= 2


def test_write_fitted_parameters_to_tables():
    """Fitted t0 and irf_fwhm (delta) must be copied back to IRFtable."""
    _require_qt()
    import os

    import numpy as np

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication, QTableWidget, QWidget

    from pyrate_ta.gui.tabs.fitting import FitTabMixin
    from pyrate_ta.results.fits import GlobalFit

    _app = QApplication.instance() or QApplication([])
    win = type("Win", (QWidget, FitTabMixin), {})()
    win.RateFitTable = QTableWidget(2, 4)
    win.IRFtable = QTableWidget(2, 4)
    fit = GlobalFit(
        taus=np.array([1.5, 5.0]),
        tau_err=np.array([0.1, 0.2]),
        is_fixed=np.array([False, False]),
        S=np.ones((5, 2)),
        R=np.zeros((10, 5)),
        model_type="Sequential",
        t=np.linspace(0, 10, 10),
        probe=np.linspace(1000, 2000, 5),
        C=np.ones((10, 2)),
        t0=-0.05,
        t0_err=0.002,
        irf_fwhm=0.18,
        irf_err=0.01,
    )
    win._write_fitted_lifetimes(fit)
    assert win.IRFtable.item(0, 0).text() == "-0.05"
    assert win.IRFtable.item(1, 0).text() == "0.18"


def test_reset_fit_resets_tables_to_defaults():
    """Resetting a fit must reset lifetime and IRF tables to default values."""
    _require_qt()
    import os

    import numpy as np

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication, QLabel, QRadioButton, QTableWidget, QWidget

    from pyrate_ta.gui.tabs.fitting import FitTabMixin
    from pyrate_ta.gui.tabs.model import ModelTabMixin
    from pyrate_ta.results.fits import GlobalFit

    _app = QApplication.instance() or QApplication([])
    win = type("Win", (QWidget, ModelTabMixin, FitTabMixin), {})()
    win.RateFitTable = QTableWidget(2, 4)
    win.IRFtable = QTableWidget(2, 4)
    win.Chi2Value = QLabel()
    win.ShowDataButton = QRadioButton()
    win.render_all = lambda: None
    win.statusBar = lambda: type("SB", (), {"showMessage": lambda *a: None})()

    # Modify values in table
    win.IRFtable.setItem(0, 0, QTableWidget().item(0, 0))
    fit = GlobalFit(
        taus=np.array([12.3, 45.6]),
        tau_err=np.array([0.1, 0.2]),
        is_fixed=np.array([False, False]),
        S=np.ones((5, 2)),
        R=np.zeros((10, 5)),
        model_type="Sequential",
        t=np.linspace(0, 10, 10),
        probe=np.linspace(1000, 2000, 5),
        C=np.ones((10, 2)),
        t0=-0.05,
        irf_fwhm=0.18,
    )
    win._write_fitted_lifetimes(fit)
    assert win.IRFtable.item(0, 0).text() == "-0.05"

    # Now reset fit
    win._reset_fit()
    # Check that t0 returned to default 0 and tau returned to default 1
    assert win.IRFtable.item(0, 0).text() == "0"
    assert win.RateFitTable.item(0, 0).text() == "1"


def test_tidy_shared_axes_aligns_spectral_axis_bounds():
    """The spectral panel x-axis must align with the main contour panel x-axis despite the colorbar."""
    import matplotlib.pyplot as plt
    import numpy as np

    from pyrate_ta.gui.tabs.data import DataTabMixin

    fig = plt.figure()
    gs = fig.add_gridspec(3, 3)
    ax_main = fig.add_subplot(gs[0:2, 0:2])
    ax_kinetics = fig.add_subplot(gs[0:2, 2])
    ax_spectra = fig.add_subplot(gs[2, 0:2])

    im = ax_main.imshow(np.random.randn(10, 10))
    fig.colorbar(im, ax=ax_main)
    fig.canvas.draw()

    win = type("Win", (DataTabMixin,), {})()
    win._axes = {"main": ax_main, "kinetics": ax_kinetics, "spectra": ax_spectra}
    win._tidy_shared_axes()

    pos_m = ax_main.get_position()
    pos_s = ax_spectra.get_position()
    assert abs(pos_s.x0 - pos_m.x0) < 1e-5
    assert abs(pos_s.x1 - pos_m.x1) < 1e-5


def test_dataset_panels_hidden_until_data_loaded():
    """Everything on the main window except DataGroup must be hidden until data is loaded."""
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.gui.mw_common import _DATASET_PANELS

    _app = QApplication.instance() or QApplication([])


    win = MainWindow()
    win.show()

    # DataGroup ("Load data" panel) should be visible
    assert win.DataGroup.isVisible()

    # All _DATASET_PANELS must be hidden when no data is loaded
    for name in _DATASET_PANELS:
        panel = getattr(win, name, None)
        assert panel is not None
        assert not panel.isVisible(), f"Panel {name} should be hidden before data is loaded"

    # Simulate successful dataset load
    t = np.linspace(-1, 10, 20)
    probe = np.array([1000.0, 1500.0])
    ds = pm.Dataset1D(np.zeros((20, 2, 1)), t, probe, {})

    win.dataset = ds
    win._set_dataset_widgets_enabled(True)

    # All _DATASET_PANELS should now be visible
    for name in _DATASET_PANELS:
        panel = getattr(win, name, None)
        assert panel.isVisible(), f"Panel {name} should be visible after data is loaded"

    # Simulate clear_data
    win.clear_data()
    for name in _DATASET_PANELS:
        panel = getattr(win, name, None)
        assert not panel.isVisible(), f"Panel {name} should be hidden after clearing data"

    win.close()


def test_scheme_source_ignores_fit_result():
    """Ensure scheme_source ignores the fit_result in favor of the current model/lifetimes in the GUI."""
    _require_qt()
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow

    _app = QApplication.instance() or QApplication([])
    win = MainWindow()

    import numpy as np
    import pymorgan as pm
    t = np.linspace(-1, 10, 20)
    probe = np.array([1000.0, 1500.0])
    ds = pm.Dataset1D(np.zeros((20, 2, 1)), t, probe, {})
    win.dataset = ds

    from pyrate_ta.models.scheme_text import scheme_from_text
    win.custom_scheme = scheme_from_text("A -> B : k1\nB -> : k2\ninit A = 1")

    win.read_lifetimes = lambda: ([1.0, 2.0], ([0.0, 0.0], [np.inf, np.inf]), [False, False])

    class MockFit:
        pass
    win.fit_result = MockFit()

    obj, taus = win.scheme_source()
    assert obj is win.custom_scheme
    assert np.allclose(taus, [1.0, 2.0])

def test_about_dialog():
    """ModernAboutDialog initializes correctly with branding, manual, and GitHub buttons."""
    _require_qt()
    from PyQt6.QtWidgets import QApplication, QLabel, QPushButton

    from pyrate_ta.gui.about_dialog import ModernAboutDialog

    _app = QApplication.instance() or QApplication([])
    dlg = ModernAboutDialog(
        title="About PyRATE-TA",
        app_name="PyRATE-TA",
        version="1.0.0",
        subtitle="Rate Analysis & Target-model Engine",
        description="Sample description.",
        manual_pdf_path="docs/main.pdf",
        website_url="https://www.unige.ch/sciences/chifi/fernandez-teran/",
        github_url="https://github.com/RJFernandezTeran/PyRATE-TA",
    )
    assert dlg.windowTitle() == "About PyRATE-TA"
    assert dlg.isModal()
    assert dlg.width() == 580
    assert dlg.height() == 540

    btn_manual = dlg.findChild(QPushButton, "btnManual")
    assert btn_manual is not None
    assert "Open User Manual" in btn_manual.text()

    btn_github = dlg.findChild(QPushButton, "btnGithub")
    assert btn_github is not None
    assert "GitHub" in btn_github.text()

    lbl_details = dlg.findChild(QLabel, "lblDetails")
    assert lbl_details is not None
    assert "https://github.com/RJFernandezTeran/PyRATE-TA" in lbl_details.text()
    assert "https://www.unige.ch/sciences/chifi/fernandez-teran/" in lbl_details.text()
    dlg.close()


def test_plot_controls_y_limits_default_to_time_limits():
    """MainWindow applies time_limits setting to plot controls on dataset load and restore."""
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    import pyrate_ta as pr
    from pyrate_ta.gui.main_window import MainWindow

    _app = QApplication.instance() or QApplication([])
    win = MainWindow()

    t = np.linspace(-1.0, 10.0, 25)
    probe = np.array([1000.0, 1500.0])
    ds = pm.Dataset1D(np.zeros((25, 2, 1)), t, probe, {})

    original = pr.get_settings()
    try:
        pr.update_settings(time_limits=(0.2, None))
        win.dataset = ds
        win.plot_controls.set_dataset(ds)
        win._apply_default_time_limits_to_plot_controls()
        win._set_dataset_widgets_enabled(True)

        assert abs(win.plot_controls.y_min.value() - 0.2) < 1e-5
        assert abs(win.plot_controls.y_max.value() - 10.0) < 1e-5

        # Modify limits and click restore
        win.plot_controls.y_min.setValue(2.0)
        win.plot_controls.restore_btn.click()
        _app.processEvents()
        assert abs(win.plot_controls.y_min.value() - 0.2) < 1e-5
        assert abs(win.plot_controls.y_max.value() - 10.0) < 1e-5
    finally:
        pr.set_settings(original)
        win.close()


def test_interactive_mode_cut_picking():
    _require_qt()
    from unittest.mock import patch

    import numpy as np
    import pymorgan as pm

    from pyrate_ta.gui.main_window import MainWindow

    win = MainWindow()
    try:
        t = np.linspace(-1, 10, 20)
        probe = np.array([1000.0, 1500.0])
        ds = pm.Dataset1D(np.zeros((20, 2, 1)), t, probe, {})
        win.dataset = ds
        win.render_all()

        assert win.PP_InteractivemodeSwitch is not None
        win.PP_InteractivemodeSwitch.setChecked(True)
        assert win._interactive() is True

        # When interactive is True, _popout('kinetics') calls _pick_cut
        with patch.object(win, "_pick_cut") as mock_pick:
            win._popout("kinetics")
            mock_pick.assert_called_once_with("kinetics")

        with patch.object(win, "_pick_cut") as mock_pick:
            win._popout("spectra")
            mock_pick.assert_called_once_with("spectra")

        # When interactive is False, _popout asks for values
        win.PP_InteractivemodeSwitch.setChecked(False)
        assert win._interactive() is False
        with patch.object(win, "_ask_cuts", return_value=None) as mock_ask:
            win._popout("kinetics")
            mock_ask.assert_called_once_with("kinetics")
    finally:
        win.close()


def test_live_cuts_axes_limits_synced_with_contour():
    _require_qt()
    import numpy as np
    import pymorgan as pm

    from pyrate_ta.gui.main_window import MainWindow

    win = MainWindow()
    try:
        t = np.linspace(0.1, 50.0, 30)
        probe = np.linspace(400.0, 700.0, 25)
        ds = pm.Dataset1D(np.ones((30, 25, 1)), t, probe, {})
        win.dataset = ds
        win.render_all()

        main = win.axis("main")
        spectra = win.axis("spectra")
        kinetics = win.axis("kinetics")

        # 1. Spectra probe X-limits must match main contour X-limits
        assert np.isclose(spectra.get_xlim()[0], main.get_xlim()[0])
        assert np.isclose(spectra.get_xlim()[1], main.get_xlim()[1])

        # 2. Kinetics delay Y-limits must match main contour Y-limits
        assert np.isclose(kinetics.get_ylim()[0], main.get_ylim()[0])
        assert np.isclose(kinetics.get_ylim()[1], main.get_ylim()[1])

        # 3. Change limits via plot controls and verify _apply_view_limits syncs all panels
        win.plot_controls.x_min.setValue(450.0)
        win.plot_controls.x_max.setValue(650.0)
        win.plot_controls.y_min.setValue(1.0)
        win.plot_controls.y_max.setValue(20.0)
        win._apply_view_limits()

        assert np.isclose(main.get_xlim()[0], 450.0)
        assert np.isclose(main.get_xlim()[1], 650.0)
        assert np.isclose(spectra.get_xlim()[0], 450.0)
        assert np.isclose(spectra.get_xlim()[1], 650.0)

        assert np.isclose(main.get_ylim()[0], 1.0)
        assert np.isclose(main.get_ylim()[1], 20.0)
        assert np.isclose(kinetics.get_ylim()[0], 1.0)
        assert np.isclose(kinetics.get_ylim()[1], 20.0)

        # 4. Release crosshair and ensure live cuts retain synced limits
        win._on_crosshair_released(500.0, 5.0)
        assert np.isclose(spectra.get_xlim()[0], 450.0)
        assert np.isclose(spectra.get_xlim()[1], 650.0)
        assert np.isclose(kinetics.get_ylim()[0], 1.0)
        assert np.isclose(kinetics.get_ylim()[1], 20.0)
    finally:
        win.close()


def test_app_initial_file_load(tmp_path):
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    t = np.linspace(0.1, 50.0, 20)
    probe = np.linspace(450.0, 650.0, 25)
    z = np.ones((20, 25, 1))
    ds = pm.Dataset1D(z, t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_file = tmp_path / "test_initial.pdat"
    pm.export_pdat(ds, pdat_file)

    win = MainWindow()
    try:
        win.load_path(str(pdat_file))
        assert win.dataset is not None
        assert len(win.dataset.delays) == 20
    finally:
        win.close()


def test_steady_state_gui_flow(tmp_path):
    _require_qt()
    from unittest.mock import patch

    import matplotlib.pyplot as plt
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    t = np.linspace(0.1, 50.0, 20)
    probe = np.linspace(450.0, 650.0, 25)
    z = np.ones((20, 25, 1))
    ds = pm.Dataset1D(z, t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_file = tmp_path / "test_ss.pdat"
    pm.export_pdat(ds, pdat_file)

    abs_file = tmp_path / "abs.csv"
    abs_file.write_text("Wavelength,Abs\n450,0.1\n550,1.0\n650,0.1\n")
    em_file = tmp_path / "em.csv"
    em_file.write_text("Wavelength,Em\n450,0.05\n580,1.2\n650,0.2\n")

    win = MainWindow()
    try:
        # 1. Elements exist
        assert hasattr(win, "PP_IncludeSS_CheckBox")
        assert hasattr(win, "PP_ShowSSbutton")
        assert hasattr(win, "PP_ClearSSbutton")
        assert hasattr(win, "PP_LoadSSabs_btn")
        assert hasattr(win, "PP_LoadSSem_btn")
        assert hasattr(win, "PP_led_SSabs")
        assert hasattr(win, "PP_led_SSem")
        assert hasattr(win, "actionPlotSteadyState")
        assert win.PP_IncludeSS_CheckBox.isChecked() is False
        assert win.PP_ShowSSbutton.isEnabled() is False
        assert win.PP_ClearSSbutton.isEnabled() is False
        assert win.actionPlotSteadyState.isEnabled() is False

        # 2. Load dataset
        win.load_path(str(pdat_file))
        assert win.dataset is not None
        assert win.PP_IncludeSS_CheckBox.isEnabled() is True
        assert win.PP_LoadSSabs_btn.isEnabled() is True
        assert win.PP_LoadSSem_btn.isEnabled() is True
        assert win.PP_ShowSSbutton.isEnabled() is False
        assert win.PP_ClearSSbutton.isEnabled() is False

        # 3. Load absorption spectrum via button click
        with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(abs_file), "")):
            win.PP_LoadSSabs_btn.click()
        assert win.ss_abs is not None
        assert win.ss_abs_spectrum is not None
        assert win.PP_ShowSSbutton.isEnabled() is True
        assert win.PP_ClearSSbutton.isEnabled() is True
        assert win.actionPlotSteadyState.isEnabled() is True

        # 4. Load emission spectrum via button click
        with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(em_file), "")):
            win.PP_LoadSSem_btn.click()
        assert win.ss_em is not None
        assert win.ss_em_spectrum is not None

        # 5. Checkbox toggling updates include_ss_spectra property
        win.PP_IncludeSS_CheckBox.setChecked(True)
        assert win.include_ss_spectra is True

        # 6. Test _show_steady_state opens figure
        with patch("matplotlib.pyplot.show"):
            win._show_steady_state()
            assert plt.get_fignums()
            plt.close("all")

        # 7. Clear reference spectra via Clear SS button click
        win.PP_ClearSSbutton.click()
        assert win.ss_abs is None
        assert win.ss_em is None
        assert win.ss_abs_spectrum is None
        assert win.ss_em_spectrum is None
        assert win.PP_ShowSSbutton.isEnabled() is False
        assert win.PP_ClearSSbutton.isEnabled() is False
        assert win.actionPlotSteadyState.isEnabled() is False
    finally:
        app.processEvents()
        win.close()
        app.processEvents()
        plt.close("all")



def test_plot_steady_state_checkbox_below_species_and_concentrations(ui_names):
    """'Plot steady-state spectra' checkbox sits in FitControlGroup below 'Plot EAS' and 'Concentrations'."""
    assert "PlotSteadyStateCheckBox" in ui_names
    root = ET.parse(UI_FILE).getroot()
    fit_group = next(w for w in root.iter("widget") if w.get("name") == "FitControlGroup")
    grid = fit_group.find("layout")
    assert grid is not None
    rows = {
        item.find("widget").get("name"): int(item.get("row"))
        for item in grid.findall("item")
        if item.find("widget") is not None
    }
    assert "PlotSpeciesSpectraButton" in rows
    assert "PlotConcProfileButton" in rows
    assert "PlotSteadyStateCheckBox" in rows
    assert rows["PlotSteadyStateCheckBox"] > rows["PlotSpeciesSpectraButton"]
    assert rows["PlotSteadyStateCheckBox"] > rows["PlotConcProfileButton"]

    chk = next(w for w in fit_group.iter("widget") if w.get("name") == "PlotSteadyStateCheckBox")
    assert chk.get("class") == "QCheckBox"
    assert chk.find("property[@name='text']/string").text == "Plot steady-state spectra"


def test_steady_state_plotted_with_species_spectra_toggle(tmp_path):
    """Steady-state absorption and emission overlays plot as shaded areas with EAS/DAS/SAS and toggle on/off."""
    _require_qt()
    from unittest.mock import patch

    import matplotlib.pyplot as plt
    import numpy as np
    import pymorgan as pm
    from matplotlib.collections import PolyCollection
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.results.fits import GlobalFit

    app = QApplication.instance() or QApplication([])
    t = np.linspace(0.1, 50.0, 20)
    probe = np.linspace(450.0, 650.0, 50)
    z = np.ones((20, 50, 1))
    ds = pm.Dataset1D(z, t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_file = tmp_path / "test_ss_eas.pdat"
    pm.export_pdat(ds, pdat_file)

    wl = np.linspace(450.0, 650.0, 50)
    abs_y = np.exp(-0.5 * ((wl - 520.0) / 25.0) ** 2)
    em_y = np.exp(-0.5 * ((wl - 580.0) / 30.0) ** 2)
    abs_file = tmp_path / "abs_dense.csv"
    abs_file.write_text("Wavelength,Abs\n" + "\n".join(f"{x:.2f},{y:.5f}" for x, y in zip(wl, abs_y, strict=False)))
    em_file = tmp_path / "em_dense.csv"
    em_file.write_text("Wavelength,Em\n" + "\n".join(f"{x:.2f},{y:.5f}" for x, y in zip(wl, em_y, strict=False)))

    win = MainWindow()
    try:
        win.load_path(str(pdat_file))
        with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(abs_file), "")):
            win.load_abs_spectrum()
        with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(em_file), "")):
            win.load_em_spectrum()

        # Loading steady-state spectra auto-checks the toggle
        assert win.PlotSteadyStateCheckBox.isChecked() is True
        assert win.plot_ss_spectra is True

        # Attach a synthetic sequential fit (EAS)
        s1 = 0.8 * np.exp(-0.5 * ((probe - 490.0) / 20.0) ** 2) - 0.5 * abs_y
        s2 = 0.4 * np.exp(-0.5 * ((probe - 540.0) / 25.0) ** 2) - 0.3 * em_y
        S = np.column_stack([s1, s2])
        C = np.column_stack([np.exp(-t / 2.0), np.exp(-t / 20.0)])
        win.fit_result = GlobalFit(
            taus=np.array([2.0, 20.0]),
            tau_err=np.array([0.1, 0.5]),
            is_fixed=np.array([False, False]),
            S=S,
            R=np.zeros((20, 50)),
            model_type="Sequential",
            t=t,
            probe=probe,
            C=C,
        )

        # 1. Embedded EAS plot renders twin axis with shaded areas (PolyCollection) and 'Abs.'/'Em.' legend
        win._render_species_spectra()
        ax_spec = win.axis("spectra")
        twins = [a for a in ax_spec.figure.axes if a is not ax_spec and getattr(a, "_sharex", None) is ax_spec]
        assert len(twins) == 1
        ax3 = twins[0]
        polys = [c for c in ax3.collections if isinstance(c, PolyCollection)]
        assert len(polys) >= 2
        leg3 = ax3.get_legend()
        assert leg3 is not None
        leg_texts = [t_obj.get_text() for t_obj in leg3.get_texts()]
        assert "Abs." in leg_texts and "Em." in leg_texts

        # 2. Toggling PlotSteadyStateCheckBox off removes the steady-state twin axis overlay
        win.PlotSteadyStateCheckBox.setChecked(False)
        app.processEvents()
        twins_off = [a for a in ax_spec.figure.axes if a is not ax_spec and getattr(a, "_sharex", None) is ax_spec]
        assert len(twins_off) == 0

        # 3. Toggling PlotSteadyStateCheckBox back on restores the shaded-area overlay
        win.PlotSteadyStateCheckBox.setChecked(True)
        app.processEvents()
        twins_on = [a for a in ax_spec.figure.axes if a is not ax_spec and getattr(a, "_sharex", None) is ax_spec]
        assert len(twins_on) == 1

        # 4. Pop-out EAS plot also renders PyMORGAN shaded-area steady-state overlays
        with patch("matplotlib.pyplot.show"):
            win._popout_species_spectra()
            pop_fig = plt.gcf()
            assert len(pop_fig.axes) >= 2
            plt.close(pop_fig)
    finally:
        app.processEvents()
        win.close()
        app.processEvents()
        plt.close("all")



def test_lda_tab_structure_and_title(ui_names):
    """The 2nd tab is titled 'LDA' and structured into 3 logical group boxes."""
    root = ET.parse(UI_FILE).getroot()
    tab_lda = next(w for w in root.iter("widget") if w.get("name") == "tabLDA")
    title_el = tab_lda.find("attribute[@name='title']/string")
    assert title_el is not None
    assert title_el.text == "LDA"

    assert "LDAGroup" in ui_names
    assert "LDASolverGroup" in ui_names
    assert "LDAPlotsGroup" in ui_names


def test_checkable_button_stylesheet_uses_neutral_unchecked_and_coloured_checked():
    """Checkable buttons render neutral slate when unchecked and active palette when checked."""
    from pyrate_ta.gui.mw_common import button_stylesheet

    ss_light = button_stylesheet("model_parallel", dark=False, checkable=True)
    # Neutral unchecked base (#f1f5f9) and model_parallel checked fill (#7c3aed)
    assert "#f1f5f9" in ss_light
    assert "QPushButton:checked" in ss_light
    assert "#5b21b6" in ss_light

    ss_dark = button_stylesheet("model_parallel", dark=True, checkable=True)
    assert "#334155" in ss_dark
    assert "#6d28d9" in ss_dark


def test_lda_manual_alpha_spinbox_toggles_and_post_lda_buttons_gated(tmp_path):
    """Manual alpha spinbox is enabled only for Manual/Fixed, and LDA plot buttons require lda_result."""
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.gui.mw_common import _LDA_ONLY_WIDGETS

    app = QApplication.instance() or QApplication([])
    t = np.linspace(0.1, 20.0, 12)
    probe = np.linspace(450.0, 650.0, 15)
    z = np.ones((12, 15, 1))
    ds = pm.Dataset1D(z, t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_file = tmp_path / "test_lda_gate.pdat"
    pm.export_pdat(ds, pdat_file)

    win = MainWindow()
    try:
        win.load_path(str(pdat_file))
        app.processEvents()

        # Default alpha method is L-Curve Corner -> manual alpha spinbox is disabled
        win.LDAAlphaCombo.setCurrentIndex(0)
        app.processEvents()
        assert win.LDAAlphaValueDoubleSpinBox.isEnabled() is False

        # Switching to Manual (fixed α) enables the manual alpha spinbox
        for idx in range(win.LDAAlphaCombo.count()):
            if "manual" in win.LDAAlphaCombo.itemText(idx).lower():
                win.LDAAlphaCombo.setCurrentIndex(idx)
                break
        app.processEvents()
        assert win.LDAAlphaValueDoubleSpinBox.isEnabled() is True

        # Before running LDA, post-LDA plot/export buttons are disabled even with a dataset loaded
        assert win.RunLDAButton.isEnabled() is True
        for wname in _LDA_ONLY_WIDGETS:
            assert getattr(win, wname).isEnabled() is False

        # When LDA result lacks D_fit/offset_spectrum, offset & fit-surface controls remain gated
        win.lda_result = object()
        win._set_lda_widgets_enabled(True)
        assert win.PlotLDAMapButton.isEnabled() is True
        assert win.PlotLDAOffsetButton.isEnabled() is False
        assert win.LDAShowFitButton.isEnabled() is False

        # Full LDAResult-like object activates all post-LDA buttons
        from types import SimpleNamespace

        win.lda_result = SimpleNamespace(D_fit=np.zeros((2, 2)), offset_spectrum=np.zeros(2))
        win._set_lda_widgets_enabled(True)
        for wname in _LDA_ONLY_WIDGETS:
            assert getattr(win, wname).isEnabled() is True

        # Clearing data resets lda_result and disables post-LDA buttons
        win.clear_data()
        assert win.lda_result is None
        for wname in _LDA_ONLY_WIDGETS:
            assert getattr(win, wname).isEnabled() is False
    finally:
        app.processEvents()
        win.close()
        app.processEvents()


def test_export_buttons_layout_and_gui_workflow(tmp_path, ui_names):
    """Export DAS/EAS/SAS and Export Conc buttons sit below Plot buttons and export CSV + TXT."""
    assert {"ExportSpeciesButton", "ExportConcButton"} <= ui_names
    assert {
        "actionExportSpectra",
        "actionExportConcentrations",
        "actionExportFitResults",
    } <= ui_names

    root = ET.parse(UI_FILE).getroot()
    fit_group = next(w for w in root.iter("widget") if w.get("name") == "FitControlGroup")
    grid = fit_group.find("layout")
    rows = {
        item.find("widget").get("name"): int(item.get("row"))
        for item in grid.findall("item")
        if item.find("widget") is not None
    }
    assert rows["ExportSpeciesButton"] == rows["PlotSpeciesSpectraButton"] + 1
    assert rows["ExportConcButton"] == rows["PlotConcProfileButton"] + 1
    assert rows["PlotSteadyStateCheckBox"] > rows["ExportSpeciesButton"]

    _require_qt()
    from unittest.mock import patch

    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.results.fits import GlobalFit

    app = QApplication.instance() or QApplication([])
    t = np.linspace(0.1, 50.0, 20)
    probe = np.linspace(450.0, 650.0, 30)
    gs = np.exp(-0.5 * ((probe - 520.0) / 20.0) ** 2)
    s1 = 0.8 * np.exp(-0.5 * ((probe - 485.0) / 18.0) ** 2) - 0.4 * gs
    s2 = 0.4 * np.exp(-0.5 * ((probe - 560.0) / 22.0) ** 2)
    S = np.column_stack([s1, s2])
    C = np.column_stack([np.exp(-t / 3.0), np.exp(-t / 25.0)])
    D = C @ S.T
    ds = pm.Dataset1D(
        D[:, :, None],
        t,
        probe,
        {"unitsT_ltx": "ps", "unitsL_lbl": "Wavelength", "unitsL_ltx": "nm"},
    )
    pdat_file = tmp_path / "gui_export_demo.pdat"
    pm.export_pdat(ds, pdat_file)
    abs_file = tmp_path / "abs_gui.csv"
    abs_file.write_text(
        "Wavelength,Abs\n" + "\n".join(f"{x:.2f},{y:.5f}" for x, y in zip(probe, gs, strict=False))
    )

    win = MainWindow()
    try:
        # Disabled before fit
        assert win.ExportSpeciesButton.isEnabled() is False
        assert win.ExportConcButton.isEnabled() is False
        assert win.ExportSurfacesButton.isEnabled() is False
        assert win.ExportAllButton.isEnabled() is False
        assert win.actionExportSpectra.isEnabled() is False
        assert win.actionExportSurfaces.isEnabled() is False
        assert win.actionExportFitZip.isEnabled() is False

        win.load_path(str(pdat_file))
        with patch("PyQt6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(abs_file), "")):
            win.load_abs_spectrum()

        # Dynamic button label tracks model family
        win.ParallelButton.setChecked(True)
        app.processEvents()
        assert win.ExportSpeciesButton.text() == "Export DAS..."
        win.SequentialButton.setChecked(True)
        app.processEvents()
        assert win.ExportSpeciesButton.text() == "Export EAS..."

        # Attach fit result and enable post-fit controls
        win.fit_result = GlobalFit(
            taus=np.array([3.0, 25.0]),
            tau_err=np.array([0.15, 1.2]),
            is_fixed=np.array([False, False]),
            S=S,
            R=np.zeros_like(D),
            model_type="Sequential",
            t=t,
            probe=probe,
            C=C,
            irf_fwhm=0.2,
            source=str(pdat_file),
            settings={"time_unit": "ps", "probe_unit": "nm", "probe_label": "Wavelength"},
        )
        for name in (
            "ExportSpeciesButton",
            "ExportConcButton",
            "ExportSurfacesButton",
            "ExportAllButton",
            "actionExportSpectra",
            "actionExportConcentrations",
            "actionExportSurfaces",
            "actionExportFitResults",
            "actionExportFitZip",
        ):
            getattr(win, name).setEnabled(True)

        ts = win.fit_result.timestamp
        out_dir = tmp_path / "exports"
        out_dir.mkdir()
        eas_target = out_dir / f"gui_export_demo_EAS_{ts}.csv"
        conc_target = out_dir / f"gui_export_demo_concentrations_{ts}.csv"

        # Enable GSB recovery -> exported CSV should carry both EAS_* and EAS_*_abs columns
        win.GSBRecoveryCheckBox.setChecked(True)
        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(eas_target), "")
        ):
            win.ExportSpeciesButton.click()
        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(conc_target), "")
        ):
            win.ExportConcButton.click()

        summary_target = out_dir / f"gui_export_demo_fit_summary_{ts}.txt"
        assert eas_target.exists()
        assert conc_target.exists()
        assert summary_target.exists()

        eas_hdr = eas_target.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert len(eas_hdr) == 5
        assert eas_hdr[1].startswith("EAS_A")
        assert eas_hdr[3].startswith("EAS_A_abs")

        conc_hdr = conc_target.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert conc_hdr[0] == "Delay (ps)"
        assert conc_hdr[-1] == "IRF"

        # Verify Export Surfaces... button (PDAT filter)
        surf_dir = tmp_path / "surf_pdat"
        surf_dir.mkdir()
        surf_choice = surf_dir / f"gui_export_demo_surfaces_{ts}.pdat"
        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName",
            return_value=(str(surf_choice), "PyMORGAN PDAT surfaces (*.pdat)"),
        ):
            win.ExportSurfacesButton.click()

        assert (surf_dir / f"gui_export_demo_data_{ts}.pdat").exists()
        assert (surf_dir / f"gui_export_demo_fit_{ts}.pdat").exists()
        assert (surf_dir / f"gui_export_demo_residuals_{ts}.pdat").exists()
        assert (surf_dir / f"gui_export_demo_fit_summary_{ts}.txt").exists()

        # Verify Export All... / File -> Export all fit results (Folder CSV)
        all_dir = tmp_path / "all_exports"
        all_dir.mkdir()
        all_choice = all_dir / f"gui_export_demo_fit_results_{ts}.csv"
        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName",
            return_value=(str(all_choice), "Folder bundle - CSV surfaces (*.csv)"),
        ):
            win.ExportAllButton.click()

        assert (all_dir / f"gui_export_demo_EAS_{ts}.csv").exists()
        assert (all_dir / f"gui_export_demo_concentrations_{ts}.csv").exists()
        assert (all_dir / f"gui_export_demo_data_{ts}.csv").exists()
        assert (all_dir / f"gui_export_demo_fit_{ts}.csv").exists()
        assert (all_dir / f"gui_export_demo_residuals_{ts}.csv").exists()
        assert (all_dir / f"gui_export_demo_fit_summary_{ts}.txt").exists()

        # Verify File -> Export all fit results to .zip...
        import zipfile

        zip_dir = tmp_path / "zip_exports"
        zip_dir.mkdir()
        zip_choice = zip_dir / f"gui_export_demo_fit_results_{ts}.zip"
        with patch(
            "PyQt6.QtWidgets.QFileDialog.getSaveFileName",
            return_value=(str(zip_choice), "Single ZIP archive - CSV surfaces (*.zip)"),
        ):
            win.actionExportFitZip.trigger()

        assert zip_choice.exists()
        assert list(zip_dir.iterdir()) == [zip_choice]
        with zipfile.ZipFile(zip_choice) as zf:
            names = set(zf.namelist())
            assert f"gui_export_demo_EAS_{ts}.csv" in names
            assert f"gui_export_demo_concentrations_{ts}.csv" in names
            assert f"gui_export_demo_data_{ts}.csv" in names
            assert f"gui_export_demo_fit_{ts}.csv" in names
            assert f"gui_export_demo_residuals_{ts}.csv" in names
            assert f"gui_export_demo_fit_summary_{ts}.txt" in names
    finally:
        app.processEvents()
        win.close()
        app.processEvents()


def test_lda_regulariser_switch_and_maxent_run(tmp_path, monkeypatch):
    """The Regulariser combo swaps the strength methods, gates the Tikhonov-only controls and runs MaxEnt."""
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(0)
    t = np.geomspace(0.05, 25.0, 40)
    ch = np.linspace(500.0, 600.0, 20)
    band = lambda c: np.exp(-((ch - c) ** 2) / (2 * 12.0**2))  # noqa: E731
    z = np.outer(np.exp(-t / 1.0), band(530) - band(570)) + np.outer(np.exp(-t / 6.0), band(530) + band(570))
    z = z + rng.normal(0, 1e-3 * np.abs(z).max(), z.shape)
    ds = pm.Dataset1D(z[:, :, None], t, ch, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_file = tmp_path / "lda_maxent.pdat"
    pm.export_pdat(ds, pdat_file)

    win = MainWindow()
    try:
        win.load_path(str(pdat_file))
        app.processEvents()
        tik_items = [win.LDAAlphaCombo.itemText(i) for i in range(win.LDAAlphaCombo.count())]
        assert win.LDARegulariserCombo.currentIndex() == 0
        assert win.LDAPointsPerDecadeSpinBox.value() == 20
        assert win.LDAPenaltyCombo.isEnabled() and not win.LDANEFDoubleSpinBox.isEnabled()
        assert not win.LDAAverageLambdaCheckBox.isEnabled()

        win.LDARegulariserCombo.setCurrentIndex(1)
        app.processEvents()
        items = [win.LDAAlphaCombo.itemText(i) for i in range(win.LDAAlphaCombo.count())]
        assert items[0].startswith("\u03c7\u00b2") and len(items) == 5
        assert not win.LDAPenaltyCombo.isEnabled() and not win.LDANonNegativeCheckBox.isEnabled()
        assert win.LDANEFDoubleSpinBox.isEnabled()
        assert not win.LDAAverageLambdaCheckBox.isEnabled()
        assert win.LDAAlphaLabel.text().startswith("\u03bb")

        monkeypatch.setattr(win, "popout_lda_map", lambda: None)
        win.LDAPointsPerDecadeSpinBox.setValue(20)
        win.run_lda_from_gui()
        app.processEvents()
        res = win.lda_result
        assert res.regulariser == "maxent" and res.alpha_method == "chi2"
        assert res.D_fit is not None and win.LDAShowFitButton.isEnabled()
        assert res.nef == win.LDANEFDoubleSpinBox.value()
        assert res.points_per_decade >= 20 - 1e-9

        # Switching alpha method to Bayesian re-enables posterior averaging
        for idx, text in enumerate(items):
            if "bayes" in text.lower():
                win.LDAAlphaCombo.setCurrentIndex(idx)
                break
        app.processEvents()
        assert win.LDAAverageLambdaCheckBox.isEnabled()

        win.LDARegulariserCombo.setCurrentIndex(0)  # and back
        app.processEvents()
        assert [win.LDAAlphaCombo.itemText(i) for i in range(win.LDAAlphaCombo.count())] == tik_items
        assert win.LDAPenaltyCombo.isEnabled()
    finally:
        win.close()


def test_lda_load_session_and_export_results(tmp_path, monkeypatch):
    """Reopening a .prlda session populates the LDA tab and exporting writes the bundle."""
    _require_qt()
    import numpy as np
    from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from pyrate_ta.fit.lda import solve_lda
    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.io.lda_session import save_lda

    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(1)
    t = np.geomspace(0.05, 25.0, 30)
    ch = np.linspace(500.0, 600.0, 12)
    band = lambda c: np.exp(-((ch - c) ** 2) / (2 * 15.0**2))  # noqa: E731
    D = np.outer(np.exp(-t / 1.0), band(530) - band(570)) + np.outer(np.exp(-t / 6.0), band(540))
    sigma = 1e-3 * np.abs(D).max()
    Dn = D + rng.normal(0, sigma, D.shape)
    res = solve_lda(
        Dn,
        t,
        n_taus=30,
        tau_range=(0.05, 50.0),
        delay_range=(0.0, 100.0),
        regulariser="maxent",
        sigma=sigma,
    )
    session_path = save_lda(tmp_path / "saved_lda.prlda", res)

    win = MainWindow()
    try:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(session_path), ""))
        win.load_lda_session()
        app.processEvents()
        assert win.lda_result.regulariser == "maxent"
        assert win.LDARegulariserCombo.currentIndex() == 1
        assert win.SaveLDASessionButton.isEnabled()
        assert win.ExportLDAResultsButton.isEnabled()

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(out_dir))
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
        win.export_lda_results()
        app.processEvents()
        assert list(out_dir.glob("*_LDA_summary_*.txt"))
        assert list(out_dir.glob("*.prlda"))
    finally:
        win.close()


def test_fit_limits_unchecked_bypasses_settings_time_limits(tmp_path):
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    import pyrate_ta as pr
    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.settings import get_settings, set_settings

    app = QApplication.instance() or QApplication([])
    t = np.linspace(-2.0, 50.0, 60)
    probe = np.linspace(500.0, 550.0, 6)
    z = np.outer(np.exp(-np.clip(t, 0.0, None) / 5.0), np.ones(6))
    ds = pm.Dataset1D(z[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_file = tmp_path / "full_span.pdat"
    pm.export_pdat(ds, pdat_file)

    prev = get_settings()
    try:
        set_settings(pr.Settings(time_limits=(1.0, 20.0)))
        win = MainWindow()
        try:
            win.load_path(str(pdat_file))
            win.FittingTabWidget.setCurrentIndex(1)
            win.LDARestrictFitCheckBox.setChecked(False)
            app.processEvents()
            d_range, p_range = win.fit_limits()
            assert d_range == pytest.approx((-2.0, 50.0))
            assert p_range is None
            assert win.describe_fit_limits() == "fitting the whole dataset"
        finally:
            win.close()
    finally:
        set_settings(prev)


def test_explorer_routing_and_lda_settings_panel(tmp_path, monkeypatch):
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication, QMessageBox

    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.gui.settings_panel import SettingsPanel

    app = QApplication.instance() or QApplication([])
    panel = SettingsPanel()
    tab_names = [panel.tabText(i) for i in range(panel.count())]
    assert "Lifetime density" in tab_names
    panel.close()

    t = np.geomspace(0.2, 40.0, 35)
    probe = np.linspace(500.0, 560.0, 8)
    z = np.outer(np.exp(-t / 4.0), np.sin(np.linspace(0.2, 2.5, 8)))
    ds = pm.Dataset1D(z[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_file = tmp_path / "explorer_route.pdat"
    pm.export_pdat(ds, pdat_file)

    win = MainWindow()
    try:
        win.load_path(str(pdat_file))
        win.FittingTabWidget.setCurrentIndex(1)
        win.LDAConstantOffsetCheckBox.setChecked(True)
        app.processEvents()

        # Verify show_lda_citations() before running uses verified Matthews + DOIs
        captured = []
        monkeypatch.setattr(QMessageBox, "information", lambda _p, _t, msg: captured.append(msg))
        win.show_lda_citations()
        assert captured and "Matthews, C. R." in captured[0]

        monkeypatch.setattr(win, "popout_lda_map", lambda: None)
        win.run_lda_from_gui()
        app.processEvents()

        assert win.PlotLDAOffsetButton.isEnabled() is True
        win.LDAShowFitButton.setChecked(True)
        app.processEvents()
        assert win.current_view() == "fit"
        assert "Fit" in win.axis("main").get_title()

        win.LDAShowResidualsButton.setChecked(True)
        app.processEvents()
        assert win.current_view() == "residuals"
        assert "Residuals" in win.axis("main").get_title()

        # Switching back to Discrete Fitting follows ShowDataButton when no global fit exists
        win.FittingTabWidget.setCurrentIndex(0)
        app.processEvents()
        assert win.current_view() == "data"
    finally:
        win.close()


def test_lda_tab_layout_no_clipped_spinboxes_and_cta_width():
    """Spinboxes have room for special values ('auto'/'Off') and Run LDA spans both columns."""
    _require_qt()
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        win.resize(1120, 900)
        win.FittingTabWidget.setCurrentIndex(1)
        win.show()
        app.processEvents()

        for name in (
            "LDATauMinDoubleSpinBox",
            "LDATauMaxDoubleSpinBox",
            "LDASVDFilterSpinBox",
            "LDABootstrapSpinBox",
        ):
            assert getattr(win, name).width() >= 95, (name, getattr(win, name).width())

        assert win.RunLDAButton.width() > win.PlotLDAMapButton.width() * 1.5
        artefact_text = win.LDACoherentArtifactCheckBox.text().lower()
        assert "coh" in artefact_text and "artefact" in artefact_text
    finally:
        win.close()
        app.processEvents()


def test_pyrate_main_window_has_multi_size_icon_and_win32_handles():
    """MainWindow loads the multi-resolution .ico and stamps Win32 icons on Windows."""
    _require_qt()
    import sys

    from PyQt6.QtGui import QGuiApplication
    from PyQt6.QtWidgets import QApplication

    from pyrate_ta.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        assert not win.windowIcon().isNull()
        sizes = {(s.width(), s.height()) for s in win.windowIcon().availableSizes()}
        assert (16, 16) in sizes and (32, 32) in sizes
        assert len(sizes) >= 6

        if sys.platform == "win32" and QGuiApplication.platformName().lower() == "windows":
            import ctypes

            user32 = ctypes.windll.user32
            get_class_long = getattr(user32, "GetClassLongPtrW", user32.GetClassLongW)
            get_class_long.restype = ctypes.c_size_t
            send_msg = user32.SendMessageW
            send_msg.restype = ctypes.c_size_t

            hwnd = int(win.winId())
            assert get_class_long(hwnd, -14) not in (0, 65579)
            assert send_msg(hwnd, 0x007F, 1, 0) != 0
            assert send_msg(hwnd, 0x007F, 0, 0) != 0
    finally:
        win.close()
        app.processEvents()




def test_gsb_interactive_controls_and_parallel_guard():
    """GSBOptionsWidget toggles with GSBRecoveryCheckBox, manual scale updates S_abs, and Parallel disables GSB."""
    _require_qt()
    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    import pyrate_ta as pr
    from pyrate_ta.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        t = np.concatenate([np.linspace(-0.5, 0.5, 8), np.geomspace(0.6, 500.0, 40)])
        probe = np.linspace(440.0, 660.0, 35)
        gs = np.exp(-0.5 * ((probe - 510.0) / 20.0) ** 2)
        s1 = 0.8 * np.exp(-0.5 * ((probe - 570.0) / 25.0) ** 2) - 0.5 * gs
        s2 = 0.6 * np.exp(-0.5 * ((probe - 600.0) / 25.0) ** 2) - 0.5 * gs
        model = pr.make_model("Sequential", 2, irf_fwhm=0.25)
        C = model.concentrations(t, taus=[5.0, 120.0])
        D = C @ np.column_stack([s1, s2]).T
        ds = pm.Dataset1D(
            D[:, :, None],
            t,
            probe,
            {"unitsT_ltx": "ps", "unitsL_lbl": "Wavelength", "unitsL_ltx": "nm"},
        )
        ds.gs_spectrum = gs
        win.dataset = ds
        win._set_dataset_widgets_enabled(True)
        win.fit_result = pr.fit_global(ds, taus=[5.0, 120.0], irf_fwhm=0.25, model_type="Sequential")
        win._sync_gsb_controls("Sequential")

        # Initially hidden when unchecked
        assert win.GSBRecoveryCheckBox.isEnabled() is True
        assert win.GSBOptionsWidget.isVisibleTo(win) is False

        # Toggling GSBRecoveryCheckBox reveals controls and populates auto alpha
        win.GSBRecoveryCheckBox.setChecked(True)
        app.processEvents()
        assert win.GSBOptionsWidget.isVisibleTo(win) is True
        resolved_auto = win._resolved_species_spectra_data(recover_gsb=True)
        assert resolved_auto is not None
        alpha_auto = float(resolved_auto[6].gs_scale)
        assert np.isclose(win.GSBScaleSpinBox.value(), alpha_auto, rtol=1e-3)

        # Manual spinbox edit switches mode to Manual (index 2) and scales S_abs
        win.GSBScaleSpinBox.setValue(alpha_auto + 0.5)
        app.processEvents()
        assert win.GSBModeComboBox.currentIndex() == 2
        resolved_man = win._resolved_species_spectra_data(recover_gsb=True)
        assert np.isclose(float(resolved_man[6].gs_scale), alpha_auto + 0.5, rtol=1e-4)
        assert np.allclose(resolved_man[1], resolved_auto[1] + 0.5 * gs[:, None], atol=1e-5)

        # Auto button switches back to Positivity (index 0)
        win.GSBAutoScaleButton.click()
        app.processEvents()
        assert win.GSBModeComboBox.currentIndex() == 0

        # Switching to Parallel disables GSB recovery and hides options
        win.ParallelButton.setChecked(True)
        app.processEvents()
        assert win.GSBRecoveryCheckBox.isEnabled() is False
        assert win.GSBOptionsWidget.isVisibleTo(win) is False
    finally:
        win.close()
        app.processEvents()


def test_gui_python_script_export_and_clipboard(tmp_path, ui_names):
    """File -> Export/Copy Python script actions follow fit/LDA state and emit valid Python."""
    _require_qt()
    import ast

    import numpy as np
    import pymorgan as pm
    from PyQt6.QtWidgets import QApplication

    import pyrate_ta as pr
    from pyrate_ta.fit.lda import solve_lda
    from pyrate_ta.gui.main_window import MainWindow

    assert "actionExportPythonScript" in ui_names
    assert "actionCopyPythonScript" in ui_names

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        # Initially disabled until a fit or LDA result exists
        assert win.actionExportPythonScript.isEnabled() is False
        assert win.actionCopyPythonScript.isEnabled() is False

        t = np.concatenate([np.linspace(-0.5, 0.5, 8), np.geomspace(0.6, 300.0, 25)])
        probe = np.linspace(450.0, 650.0, 20)
        model = pr.make_model("Sequential", 2, irf_fwhm=0.25)
        C = model.concentrations(t, taus=[4.0, 80.0])
        S = np.column_stack([
            np.exp(-0.5 * ((probe - 500.0) / 20.0) ** 2),
            np.exp(-0.5 * ((probe - 570.0) / 25.0) ** 2),
        ])
        ds_tmp = pm.Dataset1D((C @ S.T)[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
        pdat_path = tmp_path / "gui_script.pdat"
        pm.export_pdat(ds_tmp, pdat_path)

        win.load_path(str(pdat_path))
        assert win.actionExportPythonScript.isEnabled() is False

        # Set a fit result on tab 0
        win.FittingTabWidget.setCurrentIndex(0)
        win.fit_result = pr.fit_global(win.dataset, taus=[3.0, 60.0], irf_fwhm=0.25, model_type="Sequential")
        win._show_fit_result()
        app.processEvents()

        assert win.actionExportPythonScript.isEnabled() is True
        assert win.actionCopyPythonScript.isEnabled() is True

        # Copy to clipboard produces valid Python
        copied = win.copy_python_script_to_clipboard()
        assert copied is not None
        ast.parse(copied)
        assert QApplication.clipboard().text() == copied
        assert "pr.fit_global(" in copied

        # Save to .py file
        out_py = win.export_python_script_dialog(tmp_path / "exported_fit.py")
        assert out_py is not None and out_py.exists()
        ast.parse(out_py.read_text(encoding="utf-8"))

        # Switching to LDA tab with no LDA result disables actions
        win.FittingTabWidget.setCurrentIndex(1)
        app.processEvents()
        assert win.actionExportPythonScript.isEnabled() is False
        assert win.actionCopyPythonScript.isEnabled() is False

        # Setting an LDA result enables actions and generates solve_lda script
        win.lda_result = solve_lda(win.dataset, n_taus=14, tau_range=(0.5, 300.0), irf_fwhm=0.25)
        win._set_lda_widgets_enabled(True)
        app.processEvents()
        assert win.actionExportPythonScript.isEnabled() is True
        assert win.actionCopyPythonScript.isEnabled() is True
        lda_script = win.copy_python_script_to_clipboard()
        assert lda_script is not None and "solve_lda(" in lda_script
        ast.parse(lda_script)

        # Returning to tab 0 and resetting fit disables actions
        win.FittingTabWidget.setCurrentIndex(0)
        win._reset_fit()
        app.processEvents()
        assert win.actionExportPythonScript.isEnabled() is False
        assert win.actionCopyPythonScript.isEnabled() is False
    finally:
        win.close()
        app.processEvents()
