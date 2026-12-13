"""Import/export of fit sessions and tabular fit results.

**Not spectroscopy file formats.** Raw data readers (``PDAT``, ``P2DAT``, MESS
directories, ...) belong to PyMORGAN's loader registry; load through
``pymorgan.load_1D`` / ``load_2D``. A format PyRATE-TA needs and PyMORGAN lacks is
contributed upstream, or registered at runtime with
``pymorgan.register_loader`` -- never forked into this package.

What lives here is the analysis session (``.prfit`` -- a compressed ``.npz``
carrying both the arrays and a JSON reproducibility payload, so the numbers can
never be separated from the record of how they were produced) together with
clean single-header CSV exports of DAS/EAS/SAS spectra, concentration profiles
``C(t)``, and companion human-readable ``.txt`` fit summary reports.  Lifetime density
analyses have their own session (``.prlda``) and export bundle (:mod:`.lda_session`).
"""

from __future__ import annotations

from .export import (
    ExportedFitPaths,
    ExportedJointFitPaths,
    ExportedSurfacePaths,
    compute_surface_matrix,
    export_concentrations,
    export_fit_results,
    export_fit_summary,
    export_spectra,
    export_surface,
    export_surfaces,
    format_fit_report,
    make_timestamp,
)
from .lda_session import (
    LDA_FORMAT_VERSION,
    ExportedLDAPaths,
    default_lda_session_path,
    export_lda_results,
    format_lda_report,
    load_lda,
    save_lda,
)
from .script_export import export_python_script, to_python_script
from .session import (
    FORMAT_VERSION,
    LoadedFit,
    LoadedJointFit,
    default_session_path,
    load_fit,
    save_fit,
)

__all__ = [
    "save_fit",
    "load_fit",
    "LoadedFit",
    "LoadedJointFit",
    "default_session_path",
    "FORMAT_VERSION",
    "ExportedFitPaths",
    "ExportedJointFitPaths",
    "ExportedSurfacePaths",
    "compute_surface_matrix",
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
    "save_lda",
    "load_lda",
    "default_lda_session_path",
    "export_lda_results",
    "format_lda_report",
    "ExportedLDAPaths",
    "LDA_FORMAT_VERSION",
]
