.. _user_guide_gui_and_settings:

Graphical Interface & Settings
==============================

Launching the GUI
-----------------

Launch with ``uv run pyrate-ta-gui`` (or ``python -m pyrate_ta.gui``). The window reuses
PyMORGAN's ``WidgetPlot``, ``PlotControlsPanel``, and theme so the two applications look
identical side by side.

Window Layout
-------------

- **Left Column (Scrollable Control Panel):**

  - **Data:** Load, clear, and two status lamps (one for the dataset, one for per-point noise
    from a sibling ``.pdatn`` file or single-scan spread).
  - **Model Selection:** *Parallel* / *Sequential* / *Target* / *ODE-defined*.
  - **Components:** Lifetime table with initial guesses, lower/upper bounds, fixed checkboxes,
    and add/remove row controls.
  - **IRF and Time-Zero:** IRF mode (``None`` or ``Gaussian``), FWHM, :math:`t_0`, and
    *Fit coherent artefact* checkbox.
  - **Fit Options:** Algorithm (defaults to Trust Region Reflective to honour positivity bounds),
    restrict-to-display-limits, and noise weighting.
  - **Fit Control:** View selector (*Data* / *Fit* / *Residuals*), *Preview*, *FIT DATA*,
    *Reset*, statistic read-out (*SSR* or *red. chi2*), *Copy taus*, *Plot DAS/EAS/SAS*,
    *Concentrations*, *Export DAS/EAS/SAS...*, *Export Conc...*, *Export Surfaces...*,
    *Export All...* (folder or single ``.zip``), and Steady-State Reference GSB/SE de-bleaching
    controls (also reachable under **File → Export ...**).

- **Plot Area (**\ :math:`3 \times 3` **Synchronised Grid):**

  - Top-left :math:`2 \times 2` block: 2D contour map.
  - Top-right :math:`2 \times 1` column: Rotated kinetic traces (sharing the vertical delay axis
    with the contour map).
  - Bottom-left :math:`1 \times 2` row: Transient spectra (sharing the horizontal probe axis with
    the contour map).
  - Bottom-right cell: *Additional plots and cuts* buttons for multi-cut stand-alone figures.

- **Bottom Panel:** Shared PyMORGAN ``PlotControlsPanel`` (axis limits, colour scale,
  :math:`\operatorname{arcsinh}` toggle, contour levels, time-axis convention, and probe units).

Exporting Fit Results from the GUI
----------------------------------

Once a fit has run (or a ``.prfit`` session is loaded via **File → Load Fit Session...**), the
four export buttons at the bottom of **Fit Control** (mirrored under **File → Export ...**) become
active:

- **Export DAS... / Export EAS... / Export SAS...**: Writes ``<stem>_<DAS|EAS|SAS>_<timestamp>.csv``
  plus ``<stem>_fit_summary_<timestamp>.txt`` (automatically appending side-by-side ``_abs``
  columns whenever **Plot GSB-recovered positive spectra** is checked).
- **Export Conc...**: Writes ``<stem>_concentrations_<timestamp>.csv`` (including the Gaussian
  ``IRF`` column when active) plus ``<stem>_fit_summary_<timestamp>.txt``.
- **Export Surfaces...**: Exports all three 2D surfaces (``data``, ``fit``, ``residuals``) in
  ``.pdat`` orientation (**rows = delays**, **columns = probe**) plus the companion ``.txt``
  summary at once — choose **CSV**, **PyMORGAN PDAT (``.pdat``)**, **TSV**, or a single **ZIP
  Archive (``.zip``)** directly from the file-dialog format filter.
- **Export All...**: Exports the complete bundle (DAS/EAS/SAS CSV + concentrations CSV + all three
  2D surfaces + ``.txt`` fit summary) either into a folder or packed into a single ``.zip`` file
  (with CSV or PDAT surfaces selectable in the dialog filter, or directly via **File → Export All
  Fit Results (.zip)...**).

The K-Matrix Editor & Scheme Graph
----------------------------------

- **Define model...** opens the interactive reaction-scheme editor: reaction text notation on the
  left, live horizontal compartment diagram and derived :math:`\mathbf{K}` matrix on the right.
  Clicking **Update K graph** validates the syntax (reporting line numbers on error) and enables
  **OK** once valid.
- **Show kinetic graph** opens a stand-alone compartment diagram of the active model before or
  after fitting.

The LDA Tab
-----------

The **LDA** tab provides interactive Lifetime Density Analysis organised into three side-by-side
control groups:

1. **Grid & Regularisation:** Lifetime grid density (points per decade) and range
   :math:`[\tau_{\min}, \tau_{\max}]`, regulariser (**Tikhonov** or **Max. entropy (signed)**),
   MaxEnt ``NEF`` prior factor, strength selection method (L-curve / GCV / Morozov / Manual for
   Tikhonov; :math:`\chi^2 = N` / Bayesian / L-curve / GCV / Manual for MaxEnt), explicit strength
   value, and **Average over λ posterior** (Bayesian MaxEnt only).
2. **Solver Options:** SVD rank pre-filtering (:math:`K`), bootstrap iterations,
   coherent-artefact suppression, non-negative constraint (Tikhonov only), constant offset
   :math:`a_0(\lambda)` (:math:`\tau = \infty`) with optional regularisation, and
   **Restrict fit to display limits**.
3. **LDA Control & Plots:** Explorer view toggles (**Data** / **Fit** / **Residuals**),
   **Run LDA**, **Citations...**, diagnostic figures (2D map, 1D slice, L-curve / MaxEnt
   evidence, constant offset :math:`a_0(\lambda)`, Data+Fit+Res), **Save PDAT...**,
   **Save session...**, **Load session...**, **Export results...**, and map styling checkboxes
   (peak centroids, RMS dynamical content :math:`D_{\mathrm{RMS}}(\tau)`, sign inversion,
   and :math:`\tau` cropping).

Analysis & LDA Settings (``settings.toml``)
-------------------------------------------

Presentation belongs to :class:`pymorgan.settings.Settings`; PyRATE-TA's own
:class:`~pyrate_ta.settings.Settings` stores analysis-only fields in ``settings.toml``:

.. list-table:: Analysis Settings (``[fit]``, ``[solver]``, ``[paths]``)
   :header-rows: 1
   :widths: 28 18 14 40

   * - Field
     - Default
     - Group
     - Meaning
   * - ``n_components``
     - ``2``
     - ``fit``
     - Components proposed for a new fit
   * - ``model_type``
     - ``Sequential``
     - ``fit``
     - Default model family
   * - ``time_limits``
     - ``[0.2, None]``
     - ``fit``
     - Default fitting window ``[min, max]`` delays
   * - ``irf_mode``
     - ``Gaussian``
     - ``fit``
     - ``None`` / ``Gaussian``
   * - ``irf_fwhm``
     - ``None``
     - ``fit``
     - Fixed IRF width; ``None`` fits it
   * - ``ftol``
     - ``1e-8``
     - ``solver``
     - Termination tolerance on the cost
   * - ``xtol``
     - ``1e-8``
     - ``solver``
     - Termination tolerance on the parameters
   * - ``max_iterations``
     - ``2000``
     - ``solver``
     - Cap on optimiser iterations
   * - ``report_uncertainties``
     - ``True``
     - ``solver``
     - Report linearised :math:`1\sigma` errors
   * - ``use_noise_weights``
     - ``False``
     - ``solver``
     - Weight residuals by per-point noise :math:`1/\sigma`
   * - ``noise_floor_fraction``
     - ``1e-3``
     - ``solver``
     - Clip :math:`\sigma` below this fraction of the median
   * - ``degeneracy_warn_ratio``
     - ``1.2``
     - ``solver``
     - Warn when two lifetimes come within this ratio
   * - ``default_datadir``
     - ``None``
     - ``paths``
     - Default directory offered by the file dialog

.. list-table:: LDA Default Settings (``[lda]`` Section of ``settings.toml``)
   :header-rows: 1
   :widths: 28 18 54

   * - Field
     - Default
     - Meaning
   * - ``lda_points_per_decade``
     - ``20``
     - Lifetime grid points per decade
   * - ``lda_tau_min``
     - ``None``
     - Grid lower bound (``None`` = auto from delay axis)
   * - ``lda_tau_max``
     - ``None``
     - Grid upper bound (``None`` = auto from delay axis)
   * - ``lda_regulariser``
     - ``Tikhonov``
     - Regulariser: ``Tikhonov`` or ``MaxEnt`` (sign-unrestricted)
   * - ``lda_regularisation``
     - ``L-curve``
     - Strength selection: ``L-curve`` / ``GCV`` / ``Fixed`` / ``Bayesian`` / ``Discrepancy``
   * - ``lda_alpha``
     - ``1e-3``
     - Tikhonov strength when ``Fixed`` is selected
   * - ``lda_lambda``
     - ``100.0``
     - MaxEnt :math:`\lambda` when ``Fixed`` is selected
   * - ``lda_nef``
     - ``2.0``
     - MaxEnt nonlinearity enhancement factor (0 broad, 2–5 narrow)
   * - ``lda_maxent_average``
     - ``False``
     - Average MaxEnt maps over :math:`\lambda` posterior (Bayesian only)
   * - ``lda_maxent_prior``
     - ``per_point``
     - MaxEnt prior normalisation (``per_point`` / ``per_probe``)
   * - ``lda_non_negative``
     - ``False``
     - Constrain Tikhonov lifetime density distribution to :math:`\ge 0`
   * - ``lda_constant_offset``
     - ``False``
     - Include a non-decaying constant offset spectrum :math:`a_0(\lambda)` (:math:`\tau = \infty`)
   * - ``lda_penalise_offset``
     - ``False``
     - Regularise :math:`a_0(\lambda)` instead of solving it unpenalised
   * - ``lda_dynamical_content``
     - ``True``
     - Plot RMS dynamical content :math:`D_{\mathrm{RMS}}(\tau)` in the 2D LDA side panel
   * - ``lda_invert_sign``
     - ``False``
     - Flip the colour sign convention of the 2D map (:math:`-S`)
   * - ``lda_crop_tau``
     - ``False``
     - Crop the plotted :math:`\tau` axis to the fitted delay window
   * - ``lda_cmap``
     - ``DkRd/Wh/DkBu``
     - Colormap for 2D LDA contour maps
   * - ``lda_n_contours``
     - ``40``
     - Number of filled contour levels on 2D LDA maps
   * - ``lda_white_levels``
     - ``2``
     - Central white levels around zero
   * - ``lda_contour_lines``
     - ``True``
     - Overlay black contour lines on 2D LDA maps
   * - ``lda_contour_skip``
     - ``2``
     - Draw contour lines every :math:`k` filled levels
   * - ``lda_contour_color``
     - ``k``
     - Colour of overlaid contour lines
   * - ``lda_contour_linewidth``
     - ``0.5``
     - Linewidth of overlaid contour lines

.. code-block:: python

   import pyrate_ta as pr

   pr.load_settings("settings.toml")
   pr.update_settings(n_components=3, time_limits=(0.3, None))
   pr.save_settings("settings.toml")

In the GUI, **View → Settings...** opens a dual-tab editor containing both **Analysis
(PyRATE-TA)** and **Aesthetics (PyMORGAN)** so both packages' settings can be adjusted and saved
live from one dialog.
