"""PyRATE-TA: kinetic analysis of time-resolved spectroscopy data.

Multi-exponential fitting, global analysis and target analysis with rate-matrix
(K-matrix) models, and the DAS/EAS/SAS spectra that come out of them::

    import pyrate_ta as pr
    import pymorgan as pm

    data = pm.load_1D("scan.pdat", data_type="PDAT")   # PyMORGAN loads
    data.background_correct(tmin=-20, tmax=-5)         # PyMORGAN processes
    fit = pr.fit_global(data, n_components=3)          # PyRATE-TA fits
    data.plot_species_spectra(*fit.as_species_args())  # PyMORGAN plots

**Scope.** PyRATE-TA does not read files, own the dataset objects, or draw the
standard spectroscopy figures -- that is PyMORGAN's job, and PyRATE-TA builds on
it. The dependency is strictly one-way: ``pyrate_ta`` imports ``pymorgan``, never
the reverse. PyMORGAN's ``plot_species_spectra`` deliberately takes plain arrays
rather than a PyRATE-TA object so the arrow never has to reverse; the adapter
(``as_species_args``) lives on this side.

**Lazy public API.** The solvers pull in scipy, and ``pymorgan`` itself chains
in matplotlib and the loader registries -- together roughly a second. Importing
this package therefore binds only the names below; the module that provides a
name is imported the first time that name is used (PEP 562). ``import pyrate_ta as
pr`` is thus nearly free, and the GUI can put its splash screen on screen before
paying for the heavy imports.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .__about__ import __author__, __email__, __version__
from .log import configure_logging, get_logger

# Public name -> module that defines it. Kept in sync with ``__all__``; a new
# export needs one entry here.
_EXPORTS: dict[str, str] = {
    # settings
    "IRFMode": ".settings",
    "Regularisation": ".settings",
    "LDARegulariser": ".settings",
    "ensure_settings_file": ".settings",
    "settings_path": ".settings",
    "ModelType": ".settings",
    "Settings": ".settings",
    "get_settings": ".settings",
    # citations
    "cite": ".cite",
    "citation_text": ".cite",
    "citation_notice": ".cite",
    "print_citations": ".cite",
    "REFERENCES": ".cite",
    # fitting
    "fit_kinetics": ".fit",
    "fit_global": ".fit",
    "fit_target": ".fit",
    "preview_global": ".fit",
    "JointDatasetSpec": ".fit",
    "fit_global_joint": ".fit",
    "fit_target_joint": ".fit",
    "preview_global_joint": ".fit",
    "prepare": ".fit",
    "run_fit": ".fit",
    "FitOutcome": ".fit",
    "FitReport": ".fit",
    "FitStatistic": ".fit",
    "NoiseUnavailableError": ".fit",
    "build_weights": ".fit",
    "project": ".fit",
    "solve_amplitudes": ".fit",
    "solve_amplitudes_constrained": ".fit",
    "GSBConstraint": ".fit",
    "ReferenceSpectrumSpec": ".fit",
    "extract_species_spectrum": ".fit",
    "BleachRecoveryResult": ".fit",
    "compute_absolute_spectra": ".fit",
    "compute_min_gs_scale": ".fit",
    "compute_max_gs_scale": ".fit",
    "to_stimulated_emission_basis": ".fit",
    "estimate_excitation_fraction": ".fit",
    "to_molar_extinction": ".fit",
    # plots
    "plot_scheme": ".plot",
    "scheme_text": ".plot",
    "plot_matrix": ".plot",
    "plot_data_fit_residuals": ".plot",
    "plot_concentrations": ".plot",
    "plot_joint_spectra": ".plot",

    "plot_kinetics_with_residuals": ".plot",
    "plot_parameter_bars": ".plot",
    "plot_parameter_history": ".plot",
    "overlay_styles": ".plot",

    # sessions & tabular exports
    "save_fit": ".io",
    "load_fit": ".io",
    "LoadedFit": ".io",
    "LoadedJointFit": ".io",
    "ExportedFitPaths": ".io",
    "ExportedJointFitPaths": ".io",
    "ExportedSurfacePaths": ".io",
    "export_spectra": ".io",
    "export_concentrations": ".io",
    "export_surface": ".io",
    "export_surfaces": ".io",
    "export_fit_summary": ".io",
    "export_fit_results": ".io",
    "format_fit_report": ".io",
    "make_timestamp": ".io",
    "to_python_script": ".io",
    "export_python_script": ".io",
    # results
    "KineticFit": ".results",
    "GlobalFit": ".results",
    "TargetFit": ".results",
    "JointGlobalFit": ".results",
    "JointTargetFit": ".results",
    # helpers
    "parse_lifetime": ".helpers",
    "format_lifetime": ".helpers",
    # models
    "KineticModel": ".models",
    "ParallelModel": ".models",
    "SequentialModel": ".models",
    "TargetModel": ".models",
    "TargetScheme": ".models",
    "TARGET_SCHEMES": ".models",
    "make_model": ".models",
    "get_scheme": ".models",
    "scheme_from_text": ".models",
    "scheme_to_text": ".models",
    "check_scheme_text": ".models",
    "SchemeSyntaxError": ".models",
    "UserSchemeEntry": ".models",
    "user_schemes_dir": ".models",
    "list_user_schemes": ".models",
    "load_user_scheme": ".models",
    "save_user_scheme": ".models",
    "delete_user_scheme": ".models",
    "rename_user_scheme": ".models",
    "load_settings": ".settings",
    "save_settings": ".settings",
    "set_settings": ".settings",
    "update_settings": ".settings",
}

# Submodules reachable as attributes (``pr.models``) without an import.
_SUBMODULES = (
    "models",
    "fit",
    "results",
    "plot",
    "io",
    "settings",
    "log",
    "cite",
    "helpers",
)

if TYPE_CHECKING:  # keeps type checkers and IDE completion fully informed
    from .cite import (
        REFERENCES,
        citation_notice,
        citation_text,
        cite,
        print_citations,
    )
    from .fit import (
        BleachRecoveryResult,
        FitOutcome,
        FitReport,
        FitStatistic,
        GSBConstraint,
        JointDatasetSpec,
        NoiseUnavailableError,
        ReferenceSpectrumSpec,
        build_weights,
        compute_absolute_spectra,
        compute_max_gs_scale,
        compute_min_gs_scale,
        estimate_excitation_fraction,
        extract_species_spectrum,
        fit_global,
        fit_global_joint,
        fit_kinetics,
        fit_target,
        fit_target_joint,
        prepare,
        preview_global,
        preview_global_joint,
        project,
        run_fit,
        solve_amplitudes,
        solve_amplitudes_constrained,
        to_molar_extinction,
        to_stimulated_emission_basis,
    )
    from .helpers import format_lifetime, parse_lifetime
    from .io import (
        ExportedFitPaths,
        ExportedJointFitPaths,
        ExportedSurfacePaths,
        LoadedFit,
        LoadedJointFit,
        export_concentrations,
        export_fit_results,
        export_fit_summary,
        export_python_script,
        export_spectra,
        export_surface,
        export_surfaces,
        format_fit_report,
        load_fit,
        make_timestamp,
        save_fit,
        to_python_script,
    )
    from .models import (
        TARGET_SCHEMES,
        KineticModel,
        ParallelModel,
        SchemeSyntaxError,
        SequentialModel,
        TargetModel,
        TargetScheme,
        UserSchemeEntry,
        check_scheme_text,
        delete_user_scheme,
        get_scheme,
        list_user_schemes,
        load_user_scheme,
        make_model,
        rename_user_scheme,
        save_user_scheme,
        scheme_from_text,
        scheme_to_text,
        user_schemes_dir,
    )
    from .plot import (
        overlay_styles,
        plot_concentrations,
        plot_joint_spectra,
        plot_kinetics_with_residuals,
        plot_matrix,
        plot_parameter_bars,
        plot_parameter_history,
        plot_scheme,
        scheme_text,
    )
    from .results import GlobalFit, JointGlobalFit, JointTargetFit, KineticFit, TargetFit
    from .settings import (
        IRFMode,
        LDARegulariser,
        ModelType,
        Regularisation,
        Settings,
        ensure_settings_file,
        get_settings,
        load_settings,
        save_settings,
        set_settings,
        settings_path,
        update_settings,
    )


def __getattr__(name: str):
    """Import the module owning ``name`` on first access (PEP 562)."""
    module_name = _EXPORTS.get(name)
    if module_name is not None:
        value = getattr(importlib.import_module(module_name, __name__), name)
        globals()[name] = value  # cache, so this runs once per name
        return value
    if name in _SUBMODULES:
        value = importlib.import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose the lazy names to ``dir()`` and tab completion."""
    return sorted(set(__all__) | set(_SUBMODULES))


__all__ = [
    "__version__",
    "__author__",
    "__email__",
    # settings
    "Settings",
    "IRFMode",
    "Regularisation",
    "LDARegulariser",
    "ModelType",
    "ensure_settings_file",
    "settings_path",
    "get_settings",
    "set_settings",
    "update_settings",
    "load_settings",
    "save_settings",
    # citations
    "cite",
    "citation_text",
    "citation_notice",
    "print_citations",
    "REFERENCES",
    # fitting
    "fit_kinetics",
    "fit_global",
    "fit_target",
    "preview_global",
    "JointDatasetSpec",
    "fit_global_joint",
    "fit_target_joint",
    "preview_global_joint",
    "prepare",
    "run_fit",
    "FitOutcome",
    "FitReport",
    "FitStatistic",
    "NoiseUnavailableError",
    "build_weights",
    "project",
    "solve_amplitudes",
    "solve_amplitudes_constrained",
    "GSBConstraint",
    "ReferenceSpectrumSpec",
    "extract_species_spectrum",
    "BleachRecoveryResult",
    "compute_absolute_spectra",
    "compute_min_gs_scale",
    "compute_max_gs_scale",
    "to_stimulated_emission_basis",
    "estimate_excitation_fraction",
    "to_molar_extinction",
    # plots
    "plot_scheme",
    "scheme_text",
    "plot_matrix",
    "plot_data_fit_residuals",
    "plot_concentrations",
    "plot_joint_spectra",
    "plot_kinetics_with_residuals",


    "plot_parameter_bars",
    "plot_parameter_history",
    "overlay_styles",
    # sessions & tabular exports
    "save_fit",
    "load_fit",
    "LoadedFit",
    "LoadedJointFit",
    "ExportedFitPaths",
    "ExportedJointFitPaths",
    "ExportedSurfacePaths",
    "export_spectra",
    "export_concentrations",
    "export_surface",
    "export_surfaces",
    "export_fit_summary",
    "export_fit_results",
    "format_fit_report",
    "make_timestamp",
    "to_python_script",
    "export_python_script",
    # results
    "KineticFit",
    "GlobalFit",
    "TargetFit",
    "JointGlobalFit",
    "JointTargetFit",
    # helpers
    "parse_lifetime",
    "format_lifetime",
    # models
    "KineticModel",
    "ParallelModel",
    "SequentialModel",
    "TargetModel",
    "TargetScheme",
    "TARGET_SCHEMES",
    "make_model",
    "get_scheme",
    "scheme_from_text",
    "scheme_to_text",
    "check_scheme_text",
    "SchemeSyntaxError",
    "UserSchemeEntry",
    "user_schemes_dir",
    "list_user_schemes",
    "load_user_scheme",
    "save_user_scheme",
    "delete_user_scheme",
    "rename_user_scheme",
]

configure_logging()
