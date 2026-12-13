# PyRATE-TA

<img src="src/pyrate_ta/gui/icons/pirate_ship.png" alt="" width="110" align="right">

**R**ate **A**nalysis & **T**arget-model **E**ngine for **T**ransient **A**bsorption in Python

[![PyPI - Version](https://img.shields.io/pypi/v/pyrate-ta.svg?logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/pyrate-ta/)
[![GitHub Release](https://img.shields.io/github/v/release/RJFernandezTeran/PyRATE-TA?logo=github&label=Release)](https://github.com/RJFernandezTeran/PyRATE-TA/releases)
[![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![GUI: PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52.svg?logo=qt&logoColor=white)](https://riverbankcomputing.com/software/pyqt/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg?logo=pytest&logoColor=white)](tests/)
[![Requires: PyMORGAN](https://img.shields.io/badge/requires-PyMORGAN-8A2BE2.svg)](https://github.com/RJFernandezTeran/PyMORGAN)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL_3.0-blue.svg)](LICENSE)
[![CodeFactor](https://www.codefactor.io/repository/github/RJFernandezTeran/PyRATE-TA/badge)](https://www.codefactor.io/repository/github/RJFernandezTeran/PyRATE-TA)
[![GitHub Stars](https://img.shields.io/github/stars/RJFernandezTeran/PyRATE-TA?style=flat&logo=github)](https://github.com/RJFernandezTeran/PyRATE-TA/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/RJFernandezTeran/PyRATE-TA?style=flat&logo=github)](https://github.com/RJFernandezTeran/PyRATE-TA/network/members)
[![GitHub Issues](https://img.shields.io/github/issues/RJFernandezTeran/PyRATE-TA?logo=github)](https://github.com/RJFernandezTeran/PyRATE-TA/issues)
[![Downloads](https://img.shields.io/pepy/dt/pyrate-ta?label=downloads)](https://pepy.tech/project/pyrate-ta)

Kinetic analysis of ultrafast time-resolved spectroscopy data: **multi-exponential**
fitting, **global** analysis and **target** analysis with rate-matrix (K-matrix)
models, **lifetime density analysis** (LDA) with regularisation and automatic
parameter selection, and the **DAS / EAS / SAS** spectra that come out of them.

---

## Relationship to PyMORGAN

PyRATE-TA is the analysis half of a two-project pair.
[PyMORGAN](https://github.com/RJFernandezTeran/PyMORGAN) owns **loading,
processing and plotting**: the file-format readers (`PDAT`, `P2DAT`, MESS
directories, …), the `Dataset1D` / `Dataset2D` objects, the presentation
`Settings` and every Matplotlib plotter.

**The dependency is one-way: PyRATE-TA imports PyMORGAN, never the reverse.**
PyRATE-TA does not reimplement readers, dataset objects or standard figures. The
seam is deliberately narrow — PyMORGAN's `plot_species_spectra` takes plain
arrays (`Sfit`, `Taus`, `TauErr`, `isFixTau`, `modelType`) rather than a PyRATE-TA
object, so the arrow never has to reverse; the adapter (`as_species_args`) lives
on this side.

## Features

- **Shared data layer** — datasets are loaded through PyMORGAN's pluggable
  loader registry, so every format it supports (`PDAT`, `MESS_TRIR`,
  `Helios_TA`, `UniGE_fsTA`, …) is available here without a second reader. New
  formats are contributed upstream, not forked.
- **Analysis-only settings** — solver tolerances, iteration limits, default
  component count and IRF handling, round-tripped to a commented
  `settings.toml`. The dataclass field is the single source of truth:
  serialisation, type coercion and the GUI widgets are all derived from it.
  Presentation settings are deliberately *not* duplicated — style, colourmap and
  label conventions stay in `pymorgan.Settings`.
- **Global analysis by variable projection** — for fixed lifetimes the linear
  amplitudes are the least-squares solution `S = pinv(C) @ D`, so only the
  non-linear parameters reach the optimiser. Far better conditioned than fitting
  amplitudes and lifetimes jointly.
- **Kinetic models** — parallel (independent decays → DAS), sequential
  (`A → B → C` → EAS) and general compartmental K-matrix models with branching
  (→ SAS). `C(t)` by eigendecomposition where `K` is diagonalisable, by
  matrix-exponential propagation otherwise, with the near-degenerate eigenvalue
  case guarded.
- **Analytic IRF convolution** — Gaussian-convolved exponentials (exponentially
  modified Gaussian) rather than numerical convolution, with clipping (`t_min`)
  as the alternative for the coherent artefact.
- **Coherent artefact suppression** — append the IRF and its first two
  derivatives to the design matrix (`coherent_artifact=True`) so cross-phase
  modulation and Raman signals are absorbed by their own amplitudes instead of
  distorting the shortest lifetime.
- **Lifetime density analysis (LDA)** — a dense regularised grid of fixed
  lifetimes with either Tikhonov / first- or second-difference penalties or a
  sign-unrestricted **maximum-entropy (MaxEnt)** regulariser (Hobson–Lasenby
  entropy with one regularisation strength λ shared across all probes, after
  Lórenz-Fonfría & Kandori, and a tuneable NEF prior). Automatic strength
  selection by Bayesian posterior mode (MaxEnt default), L-curve corner detection,
  GCV or the χ² = N / Morozov discrepancy principle, plus optional posterior
  averaging over λ. Optional non-negative constraint (NNLS for Tikhonov), SVD
  pre-filtering, posterior and Monte Carlo bootstrap error bands, automatic peak
  centroid detection, `.prlda` session files and full export bundles (PDAT map,
  profile & scan CSVs, summary report).
- **Ground-state bleach / absolute spectra** — convert difference species
  spectra to absolute absorption spectra by adding back a scaled ground-state
  spectrum. The maximum physically allowable scale factor is computed
  automatically.
- **Constrained amplitudes** — a per-component sign mask (`sign_mask`) imposes
  non-negative (`+1`) or non-positive (`−1`) constraints on any species spectrum
  without touching the lifetimes.
- **Reproducible results** — every result carries the model identity, initial
  guesses, bounds, fixed/free masks, the delay and probe ranges actually used,
  and the solver's convergence report. A lifetime without its uncertainty and its
  fixed/free flag is not a result.
- **Fit session files** — `pr.save_fit` / `pr.load_fit` round-trip the full
  result (arrays + JSON metadata) to a `.prfit` file. A target fit reopens with
  its scheme in editable text so it can be modified without re-entering it.
- **Tabular, 2D surface & `.zip` bundle exports** — `pr.export_spectra`,
  `pr.export_concentrations`, `pr.export_surface`, `pr.export_surfaces`,
  `pr.export_fit_summary`, and `pr.export_fit_results` (also methods on `fit`
  and `LoadedFit`) write single-header CSV/TSV files with zero `#` comment lines
  (ready for OriginPro, Excel, `pandas`, and `numpy`), side-by-side `_abs`
  GSB/SE-recovered species columns, 2D `data` / `fit` / `residuals` surfaces in
  `.pdat` orientation (`rows = delays`, `cols = probe`, as `.csv`, `.tsv`, or
  native PyMORGAN `.pdat`), a companion `.txt` fit report sharing the same
  `YYYYMMDD-HHMMSS` timestamp, and optional single-file `.zip` archiving.
- **Honest convergence** — a fit that did not converge raises or is flagged;
  it is never returned as though it had. Parameters resting on a bound and
  near-degenerate lifetimes are reported explicitly.
- **Preview mode** — `pr.preview_global` evaluates a model at given lifetimes
  *without* optimising, showing what those lifetimes imply and what the residual
  would be, clearly marked as a guess rather than a result.
- **Analysis-only plots** — residual matrices, concentration profiles `C(t)`,
  K-matrix diagrams, fit-monitor bars (live parameter tracking during a fit),
  kinetic traces with residuals panels, and spectra with residuals. Everything
  PyMORGAN can already draw is delegated upstream.
- **Headless-first fitting** — every fit is reachable and testable from a plain
  script with no `QApplication`; the GUI is a caller, never a prerequisite.
- **Bundled PyQt6 GUI** (`pyrate-ta-gui`) — data loading, model building,
  global / target / LDA fitting, fit control and results inspection, reusing
  PyMORGAN's theme so the two applications look identical side by side.
- **Fast start-up** — the public API is lazy (PEP 562), so `import pyrate_ta` does
  not pay for scipy or, through PyMORGAN, matplotlib and the loader registries.
- **Logging, not prints** — library messages go through the `pyrate` logger
  (`pyrate.configure_logging()`); a console handler is attached only when the
  host has not configured logging, so it does not fight PyMORGAN's.
- **uv-managed, ruff-linted, pytest-tested.**

## Installation

### 1. Standalone Desktop Suite Installer (Windows, macOS & Linux)

To run both **PyRATE-TA** and **PyMORGAN** as standalone desktop apps without setting up Python, download the unified **PyMORGAN Suite** installer from [**GitHub Releases**](https://github.com/RJFernandezTeran/PyMORGAN/releases).

- **Automatic Update Notifications & Bleeding-Edge Sync:** On startup, PyRATE-TA automatically checks GitHub and pops up the **Update & Sync Center** when a new version is available. Click **Sync Bleeding-Edge (`main`)** to pull the latest pure-Python updates for both PyRATE-TA and PyMORGAN in seconds without reinstalling, or **Download Installer** for a full release upgrade.

---

### 2. Using PyRATE-TA & PyMORGAN in Your Own Python Environment (Conda, Jupyter, Spyder, VS Code)

#### Option A — 1-Click Local Python Setup (from the Suite Launcher or About Dialog)
Click **Setup in Local Python...** in the **PyMORGAN Suite Launcher** (or open *Help → About → Setup in Python...* inside PyRATE-TA, or run `pymorgan-setup-env` in a terminal). It auto-detects your Conda, Homebrew, system Python, or virtualenv installations (Python $\ge 3.11$), installs any missing dependencies, configures TeX Gyre Heros fonts, and links `pyrate_ta` and `pymorgan` via a live `pymorgan_suite.pth` bridge that stays automatically synced whenever you update the GUI.

#### Option B — Install Directly from PyPI (`pip` / `uv`)
Install the latest release directly from [PyPI](https://pypi.org/project/pyrate-ta/) into any Python $\ge 3.11$ environment:

```bash
pip install -U pyrate-ta pymorgan
# or with uv:
uv pip install -U pyrate-ta pymorgan

# Register bundled TeX Gyre Heros fonts in Matplotlib:
pymorgan-install-fonts
```

You can also run the GUI directly without installing using [`uvx`](https://docs.astral.sh/uv/concepts/tools/):
```bash
uvx --from pyrate-ta pyrate-ta-gui
```

---

### 3. From Source (Development)

Clone the repository and install in editable mode with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/RJFernandezTeran/PyRATE-TA.git
cd PyRATE-TA

uv venv                       # create .venv (Python >= 3.11)

# Install the package (choose one):
uv pip install -e .           # core workflow (includes PyQt6 GUI)
# or:
uv pip install -e ".[dev]"    # + ruff and pytest

uv run pymorgan-install-fonts # register PyMORGAN's fonts in this environment
```

PyMORGAN is resolved from the sibling checkout (`../PyMORGAN`) through
`[tool.uv.sources]`, so upstream edits are picked up without a reinstall. **The
two folders must stay siblings**; replace that entry with a plain version pin
once PyMORGAN is published to an index.

Console scripts installed with the package:

| Command | Purpose |
|---|---|
| `pyrate-ta-gui` | Launch the fitting interface |
| `pyrate-ta-edit-gui` | Open `main_window.ui` in Qt Designer |
| `pyrate-ta-settings` | Standalone analysis-settings editor |

## Quick start

```python
import pyrate_ta as pr
import pymorgan as pm

pm.load_settings("settings.toml")   # aesthetics: profile, labels, cmap, ...
pm.apply_style()

# --- Load and process: PyMORGAN ---
data = pm.load_1D("scan.pdat", data_type="PDAT")
data.background_correct(tmin=-20, tmax=-5)

# --- Global fit: PyRATE-TA ---
fit = pr.fit_global(data, n_components=3, model_type="Sequential")
print(fit.taus, fit.tau_err)     # lifetimes and 1-sigma uncertainties

# --- Preview (no optimisation) ---
prev = pr.preview_global(data, taus=[1.0, 10.0, 100.0])

# --- Target analysis ---
fit_t = pr.fit_target(data, scheme="A_eq_B_to_C", taus=[2.0, 5.0, 20.0, 200.0])

# --- Lifetime density analysis ---
from pyrate_ta.fit.lda import solve_lda
from pyrate_ta.io import export_lda_results, save_lda

lda = solve_lda(data, points_per_decade=20, alpha="auto", non_negative=True)
lda_me = solve_lda(data, regulariser="maxent")  # signed MaxEnt, Bayesian lambda
save_lda("run_LDA.prlda", lda_me)
export_lda_results(lda_me, "out")

# --- Plot the species spectra: PyMORGAN ---
data.plot_species_spectra(*fit.as_species_args())

# --- Save the result ---
pr.save_fit("scan_fit", fit)          # -> scan_fit.prfit

# --- Export EAS/DAS/SAS, C(t), 2D surfaces & summary (folder or single .zip) ---
fit.export_results("exports/", dataset=data)
fit.export_results("scan_bundle.zip", dataset=data, surface_format="pdat")

pm.show_plots()
```

Analysis defaults come from `pyrate.Settings` (solver tolerances, component
count, IRF handling); everything about how the figures *look* comes from
`pymorgan.Settings`.

## Project layout

```
src/pyrate_ta/
  models/        kinetic models: parallel · sequential · target (K-matrix) · irf · schemes · scheme_text
  fit/           solvers & engines: driver · engines · varpro · cost · lda · maxent (MaxEnt LDA)
                                    groundstate (absolute spectra) · constrained · prepare
  results/       KineticFit · GlobalFit · TargetFit · LDAResult · serialisation
  plot/          analysis-only views: concentrations · scheme · matrix · monitor
                                      traces (kinetics + residuals) · lda · style
  io/            sessions (.prfit, .prlda), tabular/surface/.zip exports (export.py, lda_session.py), reference spectra
  gui/           PyQt6 application (pyrate-ta-gui)
    main_window.py / .ui   window assembly, wiring, menus (layout lives in the .ui)
    settings_app.py        standalone analysis-settings editor (pyrate-ta-settings)
    settings_panel.py      embedded settings editor widget
    scheme_dialog.py / .ui target analysis model scheme builder dialog
    tabs/                  per-tab mixins: data · model · fitting · lda
    crosshair.py · designer.py · monitor.py · mw_common.py
    icons/                 application icons (pirate_ship.png)
  settings.py            Settings (TOML auto-merge, solver, model and LDA defaults, GUI field specs)
  settings.default.toml  canonical default settings template shipped with the package
  cite.py                academic citation registry and logger (pyrate-ta-cite)
  helpers.py             shared numerical and plotting helpers
  log.py                 logger factory and console configuration
examples/        runnable example scripts (quick_fit.py, lda_fit.py, lda_maxent.py)
tests/           pytest suite (headless matplotlib, offscreen Qt)
scripts/         PyRATE-TA.bat · benchmark_lda.py · bump_version.py · run_checks.py · run_changed_tests.py
docs/            LaTeX manual (main + boundary + models + fitting + gui + settings + extending + installation)
```

## Testing

```bash
uv pip install -e ".[dev]"
uv run pytest                             # full test suite
uv run python scripts/run_checks.py       # boundary, API and Qt-layout checks
```

Synthetic-recovery tests are the backbone of the suite: build data from known
parameters, fit it, assert the parameters come back within tolerance. A fitting
project without those is untested regardless of line coverage. The failure modes
are tested too — non-convergence must be flagged rather than silently returned,
and near-degenerate lifetimes must not produce exploding amplitudes unwarned.

## Linting

[Ruff](https://docs.astral.sh/ruff/) handles linting and formatting
(configured in `pyproject.toml`):

```bash
uvx ruff@latest check src tests scripts
uvx ruff@latest format src tests
```

The version string in `src/pyrate_ta/__about__.py` follows `0.x.yymmdd.devN`
(PEP 440) and is maintained by `python scripts/bump_version.py` (`--minor` for a
design bump, `--check` to verify it was bumped today).

## Citing

If you publish results obtained with PyRATE-TA, please cite:

1. The PyRATE-TA / PyMORGAN software paper — *manuscript in preparation*.
2. R. J. Fernández-Terán, E. Sucre-Rosales, L. Echevarria, F. E. Hernández,
   *A Sweet Introduction to the Mathematical Analysis of Time-Resolved Spectra
   and Complex Kinetic Mechanisms: The Chameleon Reaction Revisited*,
   J. Chem. Educ. **2022**, 99, 2327–2337.
   [10.1021/acs.jchemed.2c00104](https://doi.org/10.1021/acs.jchemed.2c00104)
3. I. H. M. van Stokkum, D. S. Larsen, R. van Grondelle, *Global and target
   analysis of time-resolved spectra*, Biochim. Biophys. Acta Bioenerg.
   **2004**, 1657, 82–104.
   [10.1016/j.bbabio.2004.04.011](https://doi.org/10.1016/j.bbabio.2004.04.011)
   — global/target analysis and variable projection.
4. M. N. Berberan-Santos, J. M. G. Martinho, *The integration of kinetic rate
   equations by matrix methods*, J. Chem. Educ. **1990**, 67, 375.
   [10.1021/ed067p375](https://doi.org/10.1021/ed067p375)
   — the eigenvector solution used by the propagator.
5. C. Slavov, H. Hartmann, J. Wachtveitl, *Implementation and Evaluation of
   Data Analysis Strategies for Time-Resolved Optical Spectroscopy*, Anal.
   Chem. **2015**, 87, 2328–2336.
   [10.1021/ac504348h](https://doi.org/10.1021/ac504348h)
   — Lifetime Density Analysis (LDA) and the OPTIMUS analysis framework.
6. P. C. Hansen, *Analysis of discrete ill-posed problems by means of the
   L-curve*, SIAM Review **1992**, 34, 561–580.
   [10.1137/1034115](https://doi.org/10.1137/1034115)
   — L-curve corner detection for LDA alpha selection.
7. M. P. Hobson, A. N. Lasenby, *The entropic prior for distributions with
   positive and negative values*, Mon. Not. R. Astron. Soc. **1998**, 298,
   905–908.
   [10.1046/j.1365-8711.1998.01707.x](https://doi.org/10.1046/j.1365-8711.1998.01707.x)
   — sign-unrestricted entropy used for maximum-entropy LDA.
8. V. A. Lórenz-Fonfría, H. Kandori, *Transformation of Time-Resolved Spectra
   to Lifetime-Resolved Spectra by Maximum Entropy Inversion of the Laplace
   Transform*, Appl. Spectrosc. **2006**, 60, 407–417.
   [10.1366/000370206776593654](https://doi.org/10.1366/000370206776593654)
   — multi-channel maximum-entropy inversion of the Laplace transform (M-MaxEnt-iLT).
9. V. A. Lórenz-Fonfría, H. Kandori, *Practical Aspects of the Maximum Entropy
   Inversion of the Laplace Transform for the Quantitative Analysis of
   Multi-Exponential Data*, Appl. Spectrosc. **2007**, 61, 74–84.
   [10.1366/000370207779701460](https://doi.org/10.1366/000370207779701460)
   — entropy choice, regularisation-parameter selection and error estimates in
   maximum-entropy LDA.
10. R. K. Bryan, *Maximum entropy analysis of oversampled data problems*, Eur.
    Biophys. J. **1990**, 18, 165–174.
    [10.1007/BF02427376](https://doi.org/10.1007/BF02427376)
    — singular-space linear algebra and Bayesian posterior for the
    regularisation parameter in maximum-entropy LDA.
11. J. Langowski, R. Bryan, *Maximum Entropy Analysis of Photon Correlation
    Spectroscopy Data Using a Bayesian Estimate for the Regularization
    Parameter*, Macromolecules **1991**, 24, 6346–6348.
    [10.1021/ma00023a045](https://doi.org/10.1021/ma00023a045)
    — Bayesian estimate of the regularisation parameter and posterior covariance.
12. P. J. Steinbach, R. Ionescu, C. R. Matthews, *Analysis of Kinetics Using a
    Hybrid Maximum-Entropy/Nonlinear-Least-Squares Method: Application to
    Protein Folding*, Biophys. J. **2002**, 82, 2244–2255.
    [10.1016/S0006-3495(02)75570-7](https://doi.org/10.1016/S0006-3495(02)75570-7)
    — hybrid maximum-entropy / nonlinear-least-squares kinetic inversion.
13. V. A. Lorenz-Fonfria, H. Kandori, *Bayesian Maximum Entropy
    (Two-Dimensional) Lifetime Distribution Reconstruction from Time-Resolved
    Spectroscopic Data*, Appl. Spectrosc. **2007**, 61, 428–443.
    [10.1366/000370207780466172](https://doi.org/10.1366/000370207780466172)
    — peak-to-peak prior model scaling and two-dimensional MaxEnt LDA.
14. J. Skilling, R. K. Bryan, *Maximum entropy image reconstruction: general
    algorithm*, Mon. Not. R. Astron. Soc. **1984**, 211, 111–124.
    [10.1093/mnras/211.1.111](https://doi.org/10.1093/mnras/211.1.111)
    — Skilling–Bryan subspace MaxEnt optimisation and $\chi^2 = N$ criterion.
15. A. T. N. Kumar, L. Zhu, J. F. Christian, A. A. Demidov, P. M. Champion,
    *On the Rate Distribution Analysis of Kinetic Data Using the Maximum Entropy
    Method: Applications to Myoglobin Relaxation on the Nanosecond and Femtosecond
    Timescales*, J. Phys. Chem. B **2001**, 105, 7847–7856.
    [10.1021/jp0101209](https://doi.org/10.1021/jp0101209)
    — signed rate-distribution inversion in transient absorption spectroscopy.
16. B. Buchli et al., *Kinetic response of a photoperturbed allosteric protein*,
    Proc. Natl. Acad. Sci. U.S.A. **2013**, 110, 11725–11730.
    [10.1073/pnas.1306323110](https://doi.org/10.1073/pnas.1306323110)
    — timescale-spectrum dynamical content metric.
17. G. Stock, P. Hamm, *A non-equilibrium approach to allosteric communication*,
    Phil. Trans. R. Soc. B **2018**, 373, 20170187.
    [10.1098/rstb.2017.0187](https://doi.org/10.1098/rstb.2017.0187)
    — RMS dynamical content profile $D_{\mathrm{RMS}}(\tau)$.
18. M. Gavish, D. L. Donoho, *The Optimal Hard Threshold for Singular Values is
    $4/\sqrt{3}$*, IEEE Trans. Inform. Theory **2014**, 60, 5040–5053.
    [10.1109/TIT.2014.2323359](https://doi.org/10.1109/TIT.2014.2323359)
    — Marchenko–Pastur singular-value noise-floor estimator in LDA.

The list is printed by `pyrate-ta-cite` and logged when the GUI starts. Routines
that implement a published method also log their own reference when they run,
so the log of a fit records which formalism produced it.

## Acknowledgements

- Development assisted by **Google Antigravity**, with all code, algorithms, and implementations manually verified and tested.
- PyRATE-TA builds upon and modernizes the original MATLAB implementation from the now-deprecated [DataAnalysis](https://github.com/RJFernandezTeran/DataAnalysis) repository, written by Dr. Ricardo J. Fernández-Terán during his PhD and validated iteratively throughout the years.

## License

Released under the [GNU Affero General Public License v3.0 (AGPLv3)](LICENSE). © 2026 Dr. Ricardo J. Fernández-Terán
