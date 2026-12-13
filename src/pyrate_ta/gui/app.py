"""Application entry point for the PyRATE-TA GUI.

Neither ``pyrate`` nor ``pymorgan`` is imported at module level: the splash
screen has to reach the screen before the pipelines (scipy, matplotlib, the
loader registries) are paid for.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from pathlib import Path

from ..log import get_logger

logger = get_logger(__name__)

_START_TIME = time.perf_counter()
_IN_EXCEPTHOOK = False

# Pin matplotlib (and our widgets) to the PyQt6 Qt binding.
os.environ.setdefault("QT_API", "pyqt6")


def _load_pymorgan_settings():
    """Activate PyMORGAN's ``settings.toml`` -- the aesthetics half.

    PyRATE-TA loads only its own file, so without this PyMORGAN's settings stayed
    at their dataclass defaults and the two applications drew the same data
    differently: the ``profile`` field selects the ``.mplstyle``, and with it the
    font stack and every font size, so a user who had chosen a profile or a
    ``font_scale`` in PyMORGAN saw neither honoured here.

    Returns the file that was read, or ``None``.
    """
    from .settings_app import pymorgan_settings_path

    cfg = pymorgan_settings_path()
    if cfg is None:
        logger.debug("no PyMORGAN settings.toml found; its defaults are used")
        return None
    try:
        import pymorgan as pm

        pm.load_settings(cfg)
    except Exception:
        logger.warning("Could not read %s; PyMORGAN's defaults are used.", cfg, exc_info=True)
        return None
    logger.info("Aesthetics from %s", cfg)
    return cfg


def _report_missing_fonts() -> list[str]:
    """Say so, once and actionably, when the preferred fonts are unavailable.

    The font stack is PyMORGAN's (``Helvetica, TeX Gyre Heros, Arial``, from its
    ``.mplstyle``) and PyRATE-TA applies it unchanged. What PyRATE-TA does *not*
    inherit is the installation: fonts are registered with the Matplotlib of one
    environment, so a PyRATE-TA virtual environment that has never run the
    installer falls back silently to DejaVu Sans -- which is why a figure can
    come out looking unlike PyMORGAN's while both claim the same style.

    Returns the preferred fonts that *are* available, so a caller can test this.
    """
    try:
        from pymorgan.fonts import (
            PREFERRED_FONTS,
            available_preferred_fonts,
            ensure_fonts_installed,
        )

        if "TeX Gyre Heros" not in available_preferred_fonts():
            ensure_fonts_installed(quiet=True)

        found = available_preferred_fonts()
    except Exception:  # pragma: no cover - PyMORGAN is a hard dependency
        logger.debug("could not query the preferred fonts", exc_info=True)
        return []
    if not found:
        logger.warning(
            "None of the preferred fonts %s are available to Matplotlib, so plots fall "
            "back to DejaVu Sans. Run 'uv run pymorgan-install-fonts' in this environment "
            "to install them (PyRATE-TA uses PyMORGAN's fonts and ships no second installer).",
            list(PREFERRED_FONTS),
        )
    else:
        logger.debug("preferred fonts available: %s", ", ".join(found))
    return found


def install_gui_excepthook(app_name: str = "PyRATE-TA") -> None:
    """Install Qt-safe global exception hooks so ``pythonw`` builds report crashes.

    Delegates to ``pymorgan.gui.app.install_gui_excepthook`` when available and
    falls back to a self-contained implementation so PyRATE-TA always surfaces
    unhandled exceptions via logs and a diagnostic dialog.
    """
    try:
        from pymorgan.gui.app import install_gui_excepthook as _pm_hook

        _pm_hook(app_name)
        return
    except Exception:
        pass

    def _can_show_dialog() -> bool:
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return False
        if "PYTEST_CURRENT_TEST" in os.environ:
            return False
        try:
            from PyQt6.QtWidgets import QApplication

            return QApplication.instance() is not None
        except Exception:
            return False

    def _excepthook(exc_type, exc_value, exc_tb):
        global _IN_EXCEPTHOOK
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        if _IN_EXCEPTHOOK:
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return

        _IN_EXCEPTHOOK = True
        try:
            tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            logger.error(
                "Unhandled exception in %s",
                app_name,
                exc_info=(exc_type, exc_value, exc_tb),
            )
            if _can_show_dialog():
                try:
                    from PyQt6.QtWidgets import QApplication, QMessageBox

                    parent = QApplication.activeWindow()
                    box = QMessageBox(parent)
                    box.setIcon(QMessageBox.Icon.Critical)
                    box.setWindowTitle(f"Unexpected Error in {app_name}")
                    box.setText(
                        f"An unexpected error occurred in {app_name}:\n\n"
                        f"{exc_type.__name__}: {exc_value}"
                    )
                    box.setDetailedText(tb_text)
                    box.exec()
                    return
                except Exception:
                    logger.debug("Failed to display GUI error dialog", exc_info=True)
            if sys.stderr is not None:
                sys.stderr.write(tb_text)
                sys.stderr.flush()
        finally:
            _IN_EXCEPTHOOK = False

    def _thread_excepthook(args: threading.ExceptHookArgs):
        if issubclass(args.exc_type, SystemExit):
            return
        logger.error(
            "Unhandled exception in worker thread %s of %s",
            getattr(getattr(args, "thread", None), "name", "<unknown>"),
            app_name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook


def main(argv: list[str] | None = None) -> int:
    """Create the QApplication, show the main window and run the event loop."""
    t_start = _START_TIME
    args = list(argv) if argv is not None else list(sys.argv)
    cli_dark = "--dark" in args
    if cli_dark:
        args = [a for a in args if a != "--dark"]
    if sys.platform.startswith("win"):
        try:
            from pymorgan.gui.console import set_windows_app_id

            set_windows_app_id("PyRATE-TA.GUI")
        except Exception:
            logger.debug("Could not set the Windows AppUserModelID.", exc_info=True)
    if (
        sys.platform.startswith("win")
        and "-platform" not in args
        and not os.environ.get("QT_QPA_PLATFORM")
    ):
        args += ["-platform", "windows:darkmode=0"]

    from pymorgan.gui.console import apply_windows_taskbar_icon, load_app_icon
    from PyQt6.QtWidgets import QApplication, QStyleFactory

    app = QApplication.instance() or QApplication(args)
    install_gui_excepthook("PyRATE-TA")

    icons_dir = Path(__file__).with_name("icons")
    ico_path = icons_dir / "pyrate_ta.ico"
    app_icon = load_app_icon(ico_path, icons_dir / "pirate_ship.png")
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    # PyRATE-TA keeps its own settings.toml (analysis + interface); the theme
    # *resolution* and preferences are PyMORGAN's, so both applications look identical.
    from pymorgan.gui.app import _resolve_theme

    from ..settings import ensure_settings_file, get_settings, load_settings

    _load_pymorgan_settings()
    try:
        load_settings(ensure_settings_file())
    except Exception:
        logger.warning(
            "Could not read settings.toml; the built-in defaults are used.", exc_info=True
        )
    style_name, dark = _resolve_theme(
        QStyleFactory, theme=get_settings().gui_theme, force_dark=cli_dark
    )
    app.setStyle(style_name)
    if app.style().objectName().lower() == "fusion":
        if dark:
            from pymorgan.gui.theme import dark_palette

            app.setPalette(dark_palette())
        else:
            fusion = QStyleFactory.create("Fusion")
            if fusion is not None:
                app.setPalette(fusion.standardPalette())

    from ..cite import citation_notice

    # Console banner: what to cite when results from this software are
    # published. Logged, not printed, so a host application keeps control.
    citation_notice()
    _report_missing_fonts()

    from .main_window import MainWindow

    initial_file = None
    for a in args[1:]:
        if not a.startswith("-") and Path(a).is_file():
            initial_file = str(Path(a).resolve())
            break

    window = MainWindow()
    if initial_file:
        try:
            window.load_path(initial_file)
            logger.info("Loaded initial file: %s", initial_file)
        except Exception:
            logger.warning("Could not open initial file: %s", initial_file, exc_info=True)

    apply_windows_taskbar_icon(
        window,
        ico_path,
        app_id="PyRATE-TA.GUI",
        display_name="PyRATE-TA",
    )
    window.show()
    app.processEvents()

    logger.info("PyRATE-TA GUI loaded in %.2f s", time.perf_counter() - t_start)
    try:
        from pymorgan.gui.console import hide_console

        hide_console()
    except Exception:
        pass
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
