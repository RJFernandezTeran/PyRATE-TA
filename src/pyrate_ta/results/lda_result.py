"""Result object for Lifetime Density Analysis (LDA)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..log import get_logger

logger = get_logger(__name__)


@dataclass
class LDAResult:
    """Result of Lifetime Density Analysis (LDA).

    Attributes
    ----------
    tau_grid : numpy.ndarray ``(M,)``
        Logarithmically spaced grid of lifetimes in dataset time units.
    S_map : numpy.ndarray ``(Np, M)``
        2D matrix of lifetime amplitudes across probe pixels.
    alpha_opt : float
        Chosen regularisation parameter alpha.
    penalty : str
        Penalty type (``"ridge"`` / ``"d1"`` / ``"d2"``).
    alpha_method : str
        Method used to pick alpha (``"lcurve"`` / ``"gcv"`` / ``"manual"``).
    l_curve_points : numpy.ndarray ``(K, 2)`` or None
        (log_residual, log_norm) points across the alpha scan for L-curve plot.
    alphas : numpy.ndarray ``(K,)`` or None
        Scanned alpha values.
    gcv_scores : numpy.ndarray ``(K,)`` or None
        Scanned GCV score values.
    residuals : numpy.ndarray ``(Nd, Np)`` or None
        Residual matrix D - D_fit.
    D_fit : numpy.ndarray ``(Nd, Np)`` or None
        Fitted data surface (exponential terms plus any offset / coherent-artefact basis).
    coherent_artifact : bool
        True when coherent-artefact columns at ``t0`` were included.
    constant_offset : bool
        True when a non-decaying constant offset spectrum ``offset_spectrum`` (``tau = inf``)
        was included in the model.
    penalise_offset : bool
        True when ``offset_spectrum`` was regularised alongside the lifetime distribution
        instead of projected out unpenalised.
    offset_spectrum : numpy.ndarray ``(Np,)`` or None
        Fitted non-decaying constant offset spectrum ``a0(probe)`` when ``constant_offset=True``.
    t : numpy.ndarray ``(Nd,)``
        Delays fitted.
    probe : numpy.ndarray ``(Np,)`` or None
        Probe wavelengths/wavenumbers.
    irf_fwhm : float or None
        IRF FWHM used in kernel construction.
    t0 : float
        Time zero offset used in kernel construction.
    regulariser : {"tikhonov", "maxent"}
        Regulariser used.  For ``"maxent"`` (sign-unrestricted maximum entropy) ``alpha_opt``
        and ``alphas`` hold Lorenz-Fonfria & Kandori's ``lambda`` (``= 2 alpha`` in Bryan's
        convention), ``l_curve_points`` are ``(log10 chi2, log10(-S))``, ``gcv_scores`` the
        GCV curve and ``log_evidence`` the global log posterior of ``alpha``.
    nef : float or None
        Nonlinearity enhancement factor of the MaxEnt prior ``M0 * 10**(-NEF) / N_k``
        (or ``M0 * 10**(-NEF)`` for ``maxent_prior="per_probe"``).
    maxent_prior : {"per_point", "per_probe"} or None
        MaxEnt prior normalisation convention (``None`` for Tikhonov or legacy sessions).
    sigma : float or None
        Noise standard deviation used to weight the MaxEnt fit.
    chi2_red : float or None
        ``chi2 / N_data`` of the final MaxEnt solution.
    entropy : float or None
        Total entropy ``S`` (<= 0) of the final MaxEnt solution.
    n_good : float or None
        Number of "good observations" (trace of the hat matrix), summed over probes.
    convergence : float or None
        Worst Bryan convergence statistic ``t`` over probes (0 for a true maximum).
    log_evidence : numpy.ndarray ``(K,)`` or None
        Global log posterior of ``alpha`` along the scan (MaxEnt, Jeffreys prior).
    bootstrap_std : numpy.ndarray ``(M,)`` or None
        1-sigma uncertainty of ``A(tau)`` from bootstrap resampling, when run.
    posterior_std : numpy.ndarray ``(M,)`` or None
        1-sigma uncertainty of ``A(tau)`` from the Gaussian posterior (columns treated as
        independent), MaxEnt only.
    alpha_averaged : bool
        True when the MaxEnt map was averaged over the ``lambda`` posterior rather than
        evaluated at its mode.
    source : str or None
        Path of the dataset the analysis was run on, when known.
    """

    tau_grid: np.ndarray
    S_map: np.ndarray
    alpha_opt: float
    penalty: str = "d2"
    alpha_method: str = "lcurve"
    l_curve_points: np.ndarray | None = None
    alphas: np.ndarray | None = None
    gcv_scores: np.ndarray | None = None
    residuals: np.ndarray | None = None
    D_fit: np.ndarray | None = None
    t: np.ndarray | None = None
    probe: np.ndarray | None = None
    irf_fwhm: float | None = None
    t0: float = 0.0
    svd_components: int = 0
    non_negative: bool = False
    coherent_artifact: bool = False
    constant_offset: bool = False
    penalise_offset: bool = False
    offset_spectrum: np.ndarray | None = None
    n_bootstraps: int = 0
    bootstrap_std: np.ndarray | None = None
    posterior_std: np.ndarray | None = None
    alpha_averaged: bool = False
    peaks: list[dict] = field(default_factory=list)
    statistic: Any = None
    delay_range: tuple[float, float] | None = None
    probe_range: tuple[float, float] | None = None
    units: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    regulariser: str = "tikhonov"
    nef: float | None = None
    maxent_prior: str | None = None
    sigma: float | None = None
    chi2_red: float | None = None
    entropy: float | None = None
    n_good: float | None = None
    convergence: float | None = None
    log_evidence: np.ndarray | None = None
    source: str | None = None

    @property
    def n_taus(self) -> int:
        return len(self.tau_grid)

    @property
    def points_per_decade(self) -> float:
        """Density (points per decade) of ``tau_grid``."""
        if self.n_taus < 2 or self.tau_grid[0] <= 0 or self.tau_grid[-1] <= self.tau_grid[0]:
            return float("nan")
        decades = float(np.log10(self.tau_grid[-1] / self.tau_grid[0]))
        return float((self.n_taus - 1) / decades)

    def integrated_dynamics(self, metric: str = "dynamical_content") -> np.ndarray:
        """Integrated dynamics profile across the lifetime grid.

        Parameters
        ----------
        metric : {"dynamical_content", "rms", "abs"}
            - ``"dynamical_content"`` / ``"rms"``: RMS dynamical content
              :math:`D_{\\mathrm{RMS}}(\\tau) = \\sqrt{\\frac{1}{N_p}\\sum_j S_{j}(\\tau)^2}`
              (Stock & Hamm 2018).
            - ``"abs"``: absolute sum :math:`A(\\tau) = \\sum_j |S_j(\\tau)|`.

        Returns
        -------
        numpy.ndarray, shape ``(M,)``
        """
        if str(metric).lower() in ("dynamical_content", "sqrt_sq", "rms", "d"):
            return np.sqrt(np.mean(self.S_map**2, axis=0))
        return np.sum(np.abs(self.S_map), axis=0)

    def find_peaks(self, metric: str = "dynamical_content", prominence: float = 0.05) -> list[dict]:
        """Auto-detect major lifetime peak centroids.

        Parameters
        ----------
        metric : {"abs", "dynamical_content"}
            Which profile metric to detect peaks on.
        prominence : float
            Peak prominence as a fraction of peak maximum.

        Returns
        -------
        list of dict with keys ``"tau"``, ``"amplitude"``, ``"index"``.
        """
        from scipy.signal import find_peaks as sc_find_peaks

        profile = self.integrated_dynamics(metric=metric)
        max_val = np.max(profile) if len(profile) > 0 and np.max(profile) > 0 else 1.0
        p_indices, _ = sc_find_peaks(profile, prominence=float(prominence) * max_val)
        return [
            {
                "tau": float(self.tau_grid[i]),
                "amplitude": float(profile[i]),
                "index": int(i),
            }
            for i in p_indices
        ]

    def citations(self) -> list[str]:
        """Return literature citations for the specific algorithms used in this LDA fit."""
        cites = [
            "Slavov, C., Hartmann, H., & Wachtveitl, J. (2015). Implementation and Evaluation of Data Analysis Strategies for Time-Resolved Optical Spectroscopy. Anal. Chem., 87(4), 2328-2336. DOI: 10.1021/ac504348h",
            "Dorlhiac, G. F., Fare, C., & van Thor, J. J. (2017). PyLDM - An open source package for lifetime density analysis of time-resolved spectroscopic data. PLOS Comput. Biol., 13(5), e1005528. DOI: 10.1371/journal.pcbi.1005528",
            "Steinbach, P. J., Ionescu, R., & Matthews, C. R. (2002). Analysis of Kinetics Using a Hybrid Maximum-Entropy/Nonlinear-Least-Squares Method: Application to Protein Folding. Biophys. J., 82(4), 2244-2255. DOI: 10.1016/S0006-3495(02)75570-7",
            "Buchli, B., Waldauer, S. A., Walser, R., Donten, M. L., Pfister, R., Blochliger, N., Steiner, S., Caflisch, A., Zerbe, O., & Hamm, P. (2013). Kinetic response of a photoperturbed allosteric protein. Proc. Natl. Acad. Sci. U.S.A., 110(29), 11725-11730. DOI: 10.1073/pnas.1306323110",
            "Stock, G., & Hamm, P. (2018). A non-equilibrium approach to allosteric communication. Phil. Trans. R. Soc. B, 373(1749), 20170187. DOI: 10.1098/rstb.2017.0187",
        ]
        if self.svd_components > 0:
            cites.append(
                "Henry, E. R., & Hofrichter, J. (1992). Singular value decomposition: Application to analysis of experimental data. Methods Enzymol., 210, 129-192. DOI: 10.1016/0076-6879(92)10010-B"
            )
        if self.svd_components > 0 or self.regulariser == "maxent":
            cites.append(
                "Gavish, M., & Donoho, D. L. (2014). The Optimal Hard Threshold for Singular Values is 4/sqrt(3). IEEE Trans. Inform. Theory, 60(8), 5040-5053. DOI: 10.1109/TIT.2014.2323359"
            )
        if self.alpha_method == "morozov":
            cites.append(
                "Morozov, V. A. (1966). On the resolution of ill-posed problems and the choice of the regularization parameter. Soviet Math. Dokl., 7, 414-417."
            )
        elif self.alpha_method == "gcv":
            cites.append(
                "Golub, G. H., Heath, M., & Wahba, G. (1979). Generalized cross-validation as a method for choosing a good ridge parameter. Technometrics, 21(2), 215-223. DOI: 10.1080/00401706.1979.10489751"
            )
        elif self.alpha_method == "lcurve":
            cites.append(
                "Hansen, P. C. (1992). Analysis of discrete ill-posed problems by means of the L-curve. SIAM Review, 34(4), 561-580. DOI: 10.1137/1034115"
            )
        if self.regulariser == "maxent":
            cites.extend(
                [
                    "Skilling, J., & Bryan, R. K. (1984). Maximum entropy image reconstruction: general algorithm. Mon. Not. R. Astron. Soc., 211(1), 111-124. DOI: 10.1093/mnras/211.1.111",
                    "Hobson, M. P., & Lasenby, A. N. (1998). The entropic prior for distributions with positive and negative values. Mon. Not. R. Astron. Soc., 298(3), 905-908. DOI: 10.1046/j.1365-8711.1998.01707.x",
                    "Kumar, A. T. N., Zhu, L., Christian, J. F., Demidov, A. A., & Champion, P. M. (2001). On the Rate Distribution Analysis of Kinetic Data Using the Maximum Entropy Method: Applications to Myoglobin Relaxation on the Nanosecond and Femtosecond Timescales. J. Phys. Chem. B, 105(32), 7847-7856. DOI: 10.1021/jp0101209",
                    "Lorenz-Fonfria, V. A., & Kandori, H. (2006). Transformation of Time-Resolved Spectra to Lifetime-Resolved Spectra by Maximum Entropy Inversion of the Laplace Transform. Appl. Spectrosc., 60(4), 407-417. DOI: 10.1366/000370206776593654",
                    "Lorenz-Fonfria, V. A., & Kandori, H. (2007). Practical Aspects of the Maximum Entropy Inversion of the Laplace Transform for the Quantitative Analysis of Multi-Exponential Data. Appl. Spectrosc., 61(1), 74-84. DOI: 10.1366/000370207779701460",
                    "Lorenz-Fonfria, V. A., & Kandori, H. (2007). Bayesian Maximum Entropy (Two-Dimensional) Lifetime Distribution Reconstruction from Time-Resolved Spectroscopic Data. Appl. Spectrosc., 61(4), 428-443. DOI: 10.1366/000370207780466172",
                    "Bryan, R. K. (1990). Maximum entropy analysis of oversampled data problems. Eur. Biophys. J., 18(3), 165-174. DOI: 10.1007/BF02427376",
                    "Langowski, J., & Bryan, R. (1991). Maximum Entropy Analysis of Photon Correlation Spectroscopy Data Using a Bayesian Estimate for the Regularization Parameter. Macromolecules, 24(23), 6346-6348. DOI: 10.1021/ma00023a045",
                ]
            )
        if self.non_negative:
            cites.append(
                "Lawson, C. L., & Hanson, R. J. (1995). Solving Least Squares Problems. SIAM, Philadelphia. DOI: 10.1137/1.9781611971217"
            )
        if self.n_bootstraps > 0:
            cites.append(
                "Efron, B., & Tibshirani, R. J. (1994). An Introduction to the Bootstrap. Chapman & Hall/CRC. DOI: 10.1201/9780429246593"
            )
        return cites

    def format_citations(self) -> str:
        """Format citations as a clean readable bulleted list."""
        cites = self.citations()
        lines = ["Recommended Literature Citations for this LDA Analysis:", ""]
        for i, c in enumerate(cites, 1):
            lines.append(f"[{i}] {c}")
        return "\n".join(lines)

    def summary(self) -> str:
        if self.regulariser == "maxent":
            prior_s = f", prior={self.maxent_prior}" if self.maxent_prior is not None else ""
            s = (
                f"LDA Result: {self.n_taus} grid points ({self.points_per_decade:.3g}/decade, "
                f"{self.tau_grid.min():.3g} to {self.tau_grid.max():.3g}), signed MaxEnt "
                f"(NEF={self.nef}{prior_s}), log10(lambda)={np.log10(self.alpha_opt):.3g} (via {self.alpha_method})"
            )
            if self.chi2_red is not None:
                s += f", chi2/N={self.chi2_red:.3g}"
            if self.alpha_averaged:
                s += ", averaged over the lambda posterior"
        else:
            s = (
                f"LDA Result: {self.n_taus} grid points ({self.points_per_decade:.3g}/decade, "
                f"{self.tau_grid.min():.3g} to {self.tau_grid.max():.3g}), "
                f"penalty={self.penalty!r}, alpha={self.alpha_opt:.4g} (via {self.alpha_method})"
            )
        if self.svd_components > 0:
            s += f", SVD filtered ({self.svd_components} comps)"
        if self.constant_offset:
            s += ", + offset (penalised)" if self.penalise_offset else ", + offset"
        if self.non_negative:
            s += ", NNLS (S>=0)"
        if self.n_bootstraps > 0:
            s += f", Bootstrapped ({self.n_bootstraps} iter)"
        return s

    def to_pdat(self, path: str | Any) -> Any:
        """Export the fitted 2D lifetime density map S(tau, lambda) as a PyMORGAN PDAT file.

        Parameters
        ----------
        path : str or Path
            Destination filepath.

        Returns
        -------
        Path
            Path to the saved PDAT file.
        """
        from pathlib import Path

        pdat_path = Path(path)
        if pdat_path.suffix.lower() != ".pdat":
            pdat_path = pdat_path.with_suffix(".pdat")

        probe = np.asarray(self.probe if self.probe is not None else np.arange(self.S_map.shape[0]), dtype=float)
        tau = np.asarray(self.tau_grid, dtype=float)
        S_map = np.asarray(self.S_map, dtype=float)  # shape (Np, M)

        units = self.units or {}
        time_unit = units.get("unitsT_ltx") or units.get("time_unit") or "ps"
        lbl = units.get("unitsL_lbl") or "Probe"
        if lbl == "Wavenumber":
            probe_unit = r"cm^{-1}"
        else:
            probe_unit = units.get("unitsL_ltx") or "nm"

        header_line = f"{time_unit}*{probe_unit}"

        # PDAT table: Row 0 is [0.0, probe_1, ...], Column 0 is [0.0, tau_1, ...]
        pdat_table = np.empty((len(tau) + 1, len(probe) + 1), dtype=float)
        pdat_table[0, 0] = 0.0
        pdat_table[0, 1:] = probe
        pdat_table[1:, 0] = tau
        pdat_table[1:, 1:] = S_map.T

        pdat_path.parent.mkdir(parents=True, exist_ok=True)
        with open(pdat_path, "w", encoding="utf-8", newline="") as f:
            f.write(f"{header_line}\n")
            np.savetxt(f, pdat_table, delimiter=",", fmt="%.18g")

        logger.info(f"Saved LDA map to PDAT: {pdat_path}")
        return pdat_path

    def to_python_script(self, dataset=None, **kwargs) -> str:
        """Generate a standalone executable Python script reproducing this LDA run."""
        from ..io.script_export import to_python_script

        return to_python_script(self, dataset=dataset, **kwargs)

    def export_script(self, path, dataset=None, **kwargs):
        """Write a reproducible Python script for this LDA run to ``path``."""
        from ..io.script_export import export_python_script

        return export_python_script(self, path, dataset=dataset, **kwargs)
