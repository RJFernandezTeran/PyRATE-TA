.. _user_guide_fitting:

Global, Target & Lifetime Density Analysis (LDA)
================================================

Variable Projection (VARPRO)
----------------------------

In the bilinear model :math:`\mathbf{D} \approx \mathbf{C}\,\mathbf{S}^{\mathsf{T}}`, the
component spectra :math:`\mathbf{S}` enter linearly. For any fixed set of non-linear parameters
(lifetimes :math:`\boldsymbol{\tau}`, time-zero :math:`t_0`, and IRF width), the best-fit spectra
are available in closed form:

.. math::

   \mathbf{S}^{\mathsf{T}} = \left(\mathbf{C}^{\mathsf{T}}\mathbf{C}\right)^{-1}\mathbf{C}^{\mathsf{T}}\mathbf{D}

Only the non-linear parameters are passed to the optimiser. For a 500-pixel, 3-component fit,
Variable Projection reduces the parameter vector from ~1500 entries to 3 and conditions the
problem far better than joint amplitude–lifetime optimisation. In practice, the linear solve is
evaluated via QR / SVD least-squares rather than forming normal equations.

Fitting Engines
---------------

.. list-table:: The Four Fitting Engines in PyRATE-TA
   :header-rows: 1
   :widths: 24 34 42

   * - Engine
     - Input Data
     - Output
   * - :func:`~pyrate_ta.fit.engines.fit_kinetics`
     - Single kinetic trace :math:`(t, y)`
     - Lifetimes & amplitudes (:class:`~pyrate_ta.results.fits.KineticFit`)
   * - :func:`~pyrate_ta.fit.engines.fit_global`
     - Full :math:`\mathbf{D}`, free :math:`\mathbf{K}`
     - Lifetimes, **DAS** or **EAS** (:class:`~pyrate_ta.results.fits.GlobalFit`)
   * - :func:`~pyrate_ta.fit.engines.fit_target`
     - Full :math:`\mathbf{D}`, fixed connectivity
     - Rate constants, **SAS** (:class:`~pyrate_ta.results.fits.TargetFit`)
   * - :func:`~pyrate_ta.fit.lda.solve_lda`
     - Full :math:`\mathbf{D}`, dense :math:`\tau` grid
     - Lifetime density map (:class:`~pyrate_ta.results.lda_result.LDAResult`)

.. code-block:: python

   import pyrate_ta as pr

   # Global analysis
   fit = pr.fit_global(data, n_components=3, model_type="Sequential")
   print(fit.taus, fit.tau_err)
   data.plot_species_spectra(*fit.as_species_args())

   # Preview (evaluates linear spectra at fixed lifetimes without optimising)
   prev = pr.preview_global(data, taus=[1.0, 10.0, 100.0])

   # Target analysis
   tfit = pr.fit_target(data, scheme="A_eq_B_to_C", taus=[2.0, 5.0, 20.0, 200.0])

   # Single-trace fit
   kfit = pr.fit_kinetics(t, y, n_components=2)

   # Lifetime Density Analysis (LDA)
   lda = pr.fit.lda.solve_lda(data, points_per_decade=20, alpha="auto", non_negative=True)

The Coherent Artefact Basis
---------------------------

Around :math:`t = 0`, ultrafast measurements often contain cross-phase modulation (XPM),
two-photon absorption, and stimulated Raman signals from the solvent and cell windows. Setting
``coherent_artifact=True`` appends three unit-normalised columns to the design matrix — the
Gaussian IRF and its first two derivatives (Kovalenko *et al.*, *Phys. Rev. A* **59**, 2369,
1999):

.. math::

   g(t), \qquad g'(t), \qquad g''(t)

Their amplitudes are solved per probe pixel via Variable Projection so the artefact is absorbed
into its own basis spectra (``fit.artefact_spectra``) rather than distorting the shortest kinetic
lifetime :math:`\tau_1`. ``fit.as_species_args()`` returns only the genuine kinetic species.

Constrained Amplitudes and Sign Masks
-------------------------------------

When physical sign constraints are imposed on species spectra, Variable Projection solves a
bounded linear least-squares problem per probe pixel (:mod:`pyrate_ta.fit.constrained`):

.. math::

   \min_{\mathbf{S}_p}\, \lVert \mathbf{C}_w\,\mathbf{S}_p - \mathbf{d}_{w,p}\rVert^2
   \quad\text{subject to}\quad
   \mathbf{l} \le \mathbf{S}_p \le \mathbf{u}

Controlled by a ``sign_mask`` array of length :math:`N_c`: ``+1`` enforces :math:`S_p \ge 0`,
``-1`` enforces :math:`S_p \le 0`, and ``0`` is unconstrained.

Steady-State Spectra & Pure Positive Species Recovery (GSB and SE)
------------------------------------------------------------------

In transient absorption, the observed differential absorbance :math:`\Delta A(t, \lambda)` is a
linear superposition of three photophysical contributions:

.. math::

   \Delta A(t, \lambda) = S_{\mathrm{ESA}}(t, \lambda) - a(t)\, \sigma_A(\lambda) - b(t)\, F(\lambda)

where :math:`S_{\mathrm{ESA}} \ge 0` is Excited-State Absorption, :math:`\sigma_A \ge 0` is
steady-state ground-state absorption (producing negative **Ground State Bleach**, GSB), and
:math:`F \ge 0` is steady-state fluorescence (producing negative **Stimulated Emission**, SE).

When steady-state absorption (:math:`\sigma_A`) and/or emission (:math:`F`) reference spectra are
provided, :mod:`pyrate_ta.fit.groundstate` extracts pure positive species absorption spectra
:math:`S_{\mathrm{abs}}(\lambda) \ge 0` using constrained non-negative least squares (NNLS):

.. math::

   \min_{a, b \ge 0} \int_{\lambda \in \Lambda_{\mathrm{neg}}} \left| S_{\mathrm{diff}}(\lambda) + a\, \sigma_A(\lambda) + b\, F(\lambda) \right|^2 \mathrm{d}\lambda

subject to the physical positivity constraint:

.. math::

   S_{\mathrm{abs}}(\lambda) = S_{\mathrm{diff}}(\lambda) + a\, \sigma_A(\lambda) + b\, F(\lambda) \ge 0 \quad \forall \lambda

In the GUI, checking **[✓] Recover pure positive spectra (GSB / SE)** switches both the embedded
preview and detached **Plot DAS/EAS/SAS** pop-out from differential spectra to reconstructed
positive absorption spectra alongside dashed :math:`-a\,\sigma_A` and :math:`-b\,F` reference
baselines.

Lifetime Density Analysis (LDA)
-------------------------------

Instead of fitting :math:`N` discrete lifetimes, LDA solves for a continuous distribution of
amplitudes over a dense, logarithmically spaced grid of fixed lifetimes via Tikhonov
regularisation (:mod:`pyrate_ta.fit.lda`):

.. math::

   \min_{\mathbf{S}^{\mathsf{T}}}
   \left\lVert \mathbf{W} \odot \left(\mathbf{D} - \mathbf{C}(\boldsymbol{\tau}_{\text{grid}})\,
   \mathbf{S}^{\mathsf{T}}\right)\right\rVert^2
   + \alpha^2 \left\lVert \mathbf{L}\,\mathbf{S}^{\mathsf{T}}\right\rVert^2

- **Regularisation operators:** Identity (``ridge``, :math:`\mathbf{L} = \mathbf{I}`), first
  difference (``d1``, :math:`\mathbf{L} = \mathbf{D}_1`, penalising slope), and second difference
  (``d2``, :math:`\mathbf{L} = \mathbf{D}_2`, penalising curvature; default).
- **Automatic** :math:`\alpha` **selection (``alpha="auto"``):**

  - ``lcurve``: Corner of the log-residual vs. log-solution-norm curve via maximum Menger
    curvature (Hansen, 1992; default).
  - ``gcv``: Generalised Cross-Validation (Golub *et al.*, 1979).
  - ``morozov``: Morozov discrepancy principle matching the pre-time-zero noise level.

- **Additional options:** ``non_negative`` (per-pixel NNLS), ``svd_components`` (top-:math:`K`
  SVD pre-filtering), ``n_bootstraps`` (Monte Carlo residual resampling), ``find_peaks``
  (automatic peak centroid detection on RMS dynamical content
  :math:`D_{\mathrm{RMS}}(\tau) = \sqrt{\frac{1}{N_p}\sum_p S_{p,i}^2}` or
  ``metric="abs"``), ``coherent_artifact``, and ``constant_offset`` (non-decaying offset
  spectrum :math:`a_0(\lambda)`, unpenalised by default or regularised with
  ``penalise_offset=True``).
- **Sign-unrestricted MaxEnt regularisation (``regulariser="maxent"``):** Replaces the
  quadratic penalty with the Hobson–Lasenby signed entropy :math:`S_1` using a single regularisation
  strength :math:`\lambda = 2\alpha` shared across all probe channels (Skilling & Bryan 1984;
  Kumar et al. 2001; Lórenz-Fonfría & Kandori 2006, 2007a, 2007b) and peak-to-peak prior
  :math:`M_{0,j} = \max_i d_{i,j} - \min_i d_{i,j}` scaled as
  :math:`M_{0,j} \cdot 10^{-\mathrm{NEF}} / N_k` per grid point
  (``nef=2.0`` default, ``maxent_prior="per_point"`` so the total prior mass and selected
  :math:`\lambda` are invariant to grid density; pass ``maxent_prior="per_probe"`` for the
  unscaled form). The grid is specified by ``points_per_decade`` (default ``20``),
  and ``n_taus`` overrides it. Solved via Newton in amplitude space with Woodbury reduction in the
  SVD singular space (Bryan 1990), estimating noise from the raw pre-:math:`t_0` baseline even when
  ``delay_range`` excludes :math:`t < t_0`. Strength selection defaults to ``"chi2"``
  (:math:`\chi^2 = N`, switching to ``"bayes"`` when ``maxent_average=True``) and also supports
  ``"bayes"``, ``"lcurve"``, ``"gcv"``, ``"gull"``, or manual :math:`\lambda`, reporting both
  analytical Gaussian posterior uncertainties (``posterior_std``) and optional linearised
  bootstrap errors.
- **Sessions & export:** ``lda_result.to_pdat(path)`` exports the 2D lifetime-density map to
  PyMORGAN's ``.pdat`` format; :func:`~pyrate_ta.io.save_lda` / :func:`~pyrate_ta.io.load_lda`
  store reproducible ``.prlda`` sessions and :func:`~pyrate_ta.io.export_lda_results` writes
  the PDAT map, lifetime profile CSV, scan CSV, companion summary ``.txt`` and ``.prlda`` session.

Weighting, Reduced :math:`\chi^2`, Uncertainties & Session Files (``.prfit``)
-----------------------------------------------------------------------------

- **Noise weighting &** :math:`\chi^2_\nu`: With weights :math:`w = 1/\sigma` from
  ``Dataset1D.noise_array()``, PyRATE-TA reports the true reduced chi-squared:

  .. math::

     \chi^{2}_{\nu} = \frac{1}{N-p}\sum_{n,k}
     \left(\frac{D_{nk} - \left(\mathbf{C}\mathbf{S}^{\mathsf{T}}\right)_{nk}}{\sigma_{nk}}\right)^{2}

  where :math:`p` counts both non-linear parameters and the :math:`N_p N_c` linear amplitudes
  (with the non-linear-only denominator also recorded on ``FitStatistic.value_nonlinear_dof``).
- **Reproducible Fit Sessions (**\ ``.prfit``\ **):** :func:`pyrate_ta.save_fit` writes a
  compressed archive containing all fitted arrays and a JSON provenance payload (model family,
  scheme text, initial guesses, bounds, fixed mask, delay/probe limits, and convergence report):

  .. code-block:: python

     path = pr.save_fit("scan_fit", fit)     # -> scan_fit.prfit
     prev = pr.load_fit("scan_fit.prfit")
     print(prev.summary())
     print(prev.taus)


Tabular CSV, 2D Surface & ``.zip`` Bundle Exports
-------------------------------------------------

Every fit result (:class:`~pyrate_ta.results.fits.KineticFit`,
:class:`~pyrate_ta.results.fits.GlobalFit`, :class:`~pyrate_ta.results.fits.TargetFit`) and
reopened session (:class:`~pyrate_ta.io.session.LoadedFit`) provides direct export methods backed
by :mod:`pyrate_ta.io.export`:

- **Single-header CSV/TSV tables (zero** ``#`` **lines by default):** Line 1 is the column header
  and lines 2+ are numeric values, opening directly in OriginPro, Excel, Igor Pro,
  ``pandas.read_csv(path)``, and ``numpy.loadtxt(path, delimiter=",", skiprows=1)``.
- **DAS / EAS / SAS spectra** (:func:`~pyrate_ta.io.export.export_spectra`): Exports the fitted
  probe axis alongside ``DAS_S1 (...)``, ``EAS_S1 (...)``, or ``SAS_A`` columns. When GSB/SE
  recovery is enabled (``recover_gsb=True``), de-bleached ``_abs`` columns are appended
  side-by-side in the same CSV.
- **Concentration profiles** :math:`C(t)` (:func:`~pyrate_ta.io.export.export_concentrations`):
  Exports ``Delay (<unit>)``, each kinetic population column, and (by default when present) the
  Gaussian ``IRF`` envelope.
- **2D Data, Fit & Residual surfaces** (:func:`~pyrate_ta.io.export.export_surface`,
  :func:`~pyrate_ta.io.export.export_surfaces`): Strictly follows the PyMORGAN ``.pdat``
  orientation (**rows = delays** :math:`N_d`, **columns = probe** :math:`N_p`; never transposed).
  Supports ``.csv``, ``.tsv``, and native ``.pdat`` (via :func:`pymorgan.write_pdat`, which loads
  straight back into ``pymorgan.load_1D``). All three surfaces share the exact fitted
  :math:`(t, \text{probe})` window so ``data - fit == residuals`` holds identically even when
  reconstructed from a standalone ``.prfit`` file.
- **Unified timestamp, companion** ``.txt`` **report &** ``.zip`` **archiving**
  (:func:`~pyrate_ta.io.export.export_fit_summary`,
  :func:`~pyrate_ta.io.export.export_fit_results`): Every file in an export shares the fit's
  ``YYYYMMDD-HHMMSS`` timestamp, paired with ``<stem>_fit_summary_<timestamp>.txt`` (convergence,
  lifetimes & :math:`1\sigma` errors, target :math:`\mathbf{K}` matrix & eigenvalues,
  :math:`\chi^2_\nu` / SSR, GSB/SE scale factors, and citations). Pass ``as_zip=True`` or a
  ``.zip`` destination path to pack all files into a single archive:

.. code-block:: python

   # Export individual CSVs or PDAT surfaces
   fit.export_spectra("scan_EAS.csv", dataset=data, recover_gsb=True)
   fit.export_concentrations("scan_C.csv", dataset=data)
   fit.export_surface("scan_fit.pdat", kind="fit", dataset=data)

   # Export complete folder bundle (EAS/DAS/SAS + C(t) + data/fit/residuals + summary.txt)
   paths = fit.export_results("exports/", dataset=data, recover_gsb=True)

   # Or pack everything (with PDAT surfaces) into a single .zip file
   bundle = fit.export_results("exports/scan_bundle.zip", dataset=data, surface_format="pdat")
