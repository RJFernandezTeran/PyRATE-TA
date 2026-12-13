"""Lifetime Density Analysis (LDA) solver module.

Instead of fitting N discrete lifetimes, LDA solves for a continuous distribution
of amplitudes over a dense, logarithmically spaced grid of fixed lifetimes:

.. math:: \\min_{\\mathbf{S}^{\\mathsf{T}}} \\lVert \\mathbf{W} \\odot (\\mathbf{D} - \\mathbf{C}(\\boldsymbol{\\tau}_{grid}) \\mathbf{S}^{\\mathsf{T}}) \\rVert^2 + \\alpha^2 \\lVert \\mathbf{L} \\mathbf{S}^{\\mathsf{T}} \\rVert^2

Supports Tikhonov (ridge L=I), 1st-derivative (L=D1), and 2nd-derivative (L=D2)
smoothness penalties, with L-curve corner detection and GCV alpha selection.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..cite import cite
from ..log import get_logger
from ..models import ParallelModel
from ..results.lda_result import LDAResult

logger = get_logger(__name__)


def build_penalty_matrix(M: int, penalty: str = "d2") -> np.ndarray:
    """Build regularisation penalty matrix L of shape (K, M).

    Parameters
    ----------
    M : int
        Number of grid points in the lifetime axis.
    penalty : {"ridge", "identity", "d1", "d2"}
        Penalty type.

    Returns
    -------
    numpy.ndarray
    """
    p = penalty.lower()
    if p in ("ridge", "identity", "l0"):
        return np.eye(M, dtype=float)
    elif p in ("d1", "1st_derivative"):
        L = np.zeros((M - 1, M), dtype=float)
        for i in range(M - 1):
            L[i, i] = -1.0
            L[i, i + 1] = 1.0
        return L
    elif p in ("d2", "2nd_derivative", "smoothness"):
        L = np.zeros((M - 2, M), dtype=float)
        for i in range(M - 2):
            L[i, i] = 1.0
            L[i, i + 1] = -2.0
            L[i, i + 2] = 1.0
        return L
    else:
        raise ValueError(f"Unknown penalty matrix type: {penalty!r}")


def _find_l_curve_corner(log_res: np.ndarray, log_norm: np.ndarray, alphas: np.ndarray) -> int:
    """Find index of the vertex / maximum curvature corner on the L-curve.

    Normalizes (log_res, log_norm) to [0, 1] to ensure scale-invariance between
    residual norm and solution norm, computes 2D parametric curvature kappa(s)
    parameterized by s = log10(alpha), and trims boundary regions to avoid
    spurious blowups at the over-smoothed bottom-right tail.
    """
    alphas = np.asarray(alphas, dtype=float)
    s = np.log10(alphas)
    x = np.asarray(log_res, dtype=float)
    y = np.asarray(log_norm, dtype=float)
    N = len(s)

    if N < 5:
        return int(np.argmin(x**2 + y**2))

    # Scale normalization to [0, 1] for balanced 2D geometry
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    if (x_max - x_min) < 1e-12 or (y_max - y_min) < 1e-12:
        return int(N // 2)

    xn = (x - x_min) / (x_max - x_min)
    yn = (y - y_min) / (y_max - y_min)

    # Parametric spline smoothing on normalized coordinates
    try:
        from scipy.interpolate import UnivariateSpline

        spl_x = UnivariateSpline(s, xn, s=0.005 * N, k=min(3, N - 1))
        spl_y = UnivariateSpline(s, yn, s=0.005 * N, k=min(3, N - 1))
        dx = spl_x.derivative(1)(s)
        ddx = spl_x.derivative(2)(s)
        dy = spl_y.derivative(1)(s)
        ddy = spl_y.derivative(2)(s)
    except Exception:
        dx = np.gradient(xn, s)
        ddx = np.gradient(dx, s)
        dy = np.gradient(yn, s)
        ddy = np.gradient(dy, s)

    # 2D Parametric Curvature formula in normalized space
    denom = (dx**2 + dy**2) ** 1.5
    denom = np.where(denom <= 1e-12, 1e-12, denom)
    curvature = (dx * ddy - dy * ddx) / denom

    # Discard boundary artifacts (outer 8% of scan on each side) where derivatives vanish
    trim = max(2, int(0.08 * N))
    interior_curvature = np.full(N, -np.inf)
    interior_curvature[trim:-trim] = curvature[trim:-trim]

    # If curvature has a distinct positive maximum in the interior, that is the vertex
    if np.max(interior_curvature) > 0:
        corner_idx = int(np.argmax(interior_curvature))
    else:
        # Fallback: minimum distance to the ideal corner (0, 0) in normalized space
        corner_idx = int(np.argmin(xn**2 + yn**2))

    return corner_idx


def _raw_baseline_sigma(data, t_arr: np.ndarray, t0: float, detector: int, probe_range) -> float | None:
    """Estimate pre-``t0`` baseline noise from raw ``Dataset1D`` delays when clipped by ``delay_range``."""
    from .prepare import is_dataset

    if np.sum(np.asarray(t_arr) < t0) >= 3 or not is_dataset(data):
        return None
    raw_delays = np.asarray(data.delays, dtype=float).ravel()
    pre = raw_delays < t0
    if int(np.sum(pre)) < 3:
        return None
    Z = np.asarray(data.Z, dtype=float)
    if Z.ndim == 2:
        Z = Z[:, :, None]
    mat = Z[:, :, int(detector)]
    if probe_range is not None:
        probe = np.asarray(data.probe, dtype=float).ravel()
        lo, hi = sorted((float(probe_range[0]), float(probe_range[1])))
        keep_p = (probe >= lo) & (probe <= hi)
        if np.any(keep_p):
            mat = mat[:, keep_p]
    return float(np.std(mat[pre, :]))


def _solve_lda_maxent(
    *,
    D: np.ndarray,
    D_fit: np.ndarray,
    C: np.ndarray,
    C_ca: np.ndarray | None,
    tau_grid: np.ndarray,
    t_arr: np.ndarray,
    probe,
    prob,
    alpha: float | str,
    alpha_method: str,
    alphas: np.ndarray | None,
    nef: float,
    sigma: float | None,
    baseline_sigma: float | None,
    tol: float,
    average: bool,
    prior_norm: str,
    constant_offset: bool,
    penalise_offset: bool,
    non_negative: bool,
    n_bootstraps: int,
    find_peaks: bool,
    svd_components: int,
    irf_fwhm: float | None,
    t0: float,
    units: dict,
    callback: Callable[[int, int, str], None] | None,
) -> LDAResult:
    """Sign-unrestricted maximum-entropy LDA (see :mod:`pyrate_ta.fit.maxent`).

    One regularisation strength is shared by all probes ("global" M-MaxEnt-iLT,
    Lorenz-Fonfria & Kandori 2006).  Coherent-artefact columns, if any, are projected
    out of kernel and data (variable projection) and so stay outside the entropy.
    The user-facing strength is Lorenz-Fonfria & Kandori's ``lambda = 2 alpha``.
    """
    from . import maxent

    if non_negative:
        raise ValueError("non_negative is a Tikhonov option; MaxEnt is sign-unrestricted by design")
    method = {"morozov": "chi2"}.get(alpha_method, alpha_method)
    if method not in {"bayes", "chi2", "gull", "lcurve", "gcv", "manual"}:
        raise ValueError(f"unknown alpha_method {alpha_method!r} for the maxent regulariser")
    if isinstance(alpha, (int, float)):
        method = "manual"
    if not np.isfinite(nef) or not 0.0 <= nef <= 8.0:
        raise ValueError("nef must lie in [0, 8] (typically 0-5)")
    if average and method != "bayes":
        raise ValueError("maxent_average requires alpha_method='bayes'")
    prior_norm = str(prior_norm).lower()
    if prior_norm not in ("per_point", "per_probe"):
        raise ValueError("maxent_prior must be 'per_point' or 'per_probe'")

    Nd, Np = D.shape
    n_taus = C.shape[1]
    if sigma is not None:
        sig = float(sigma)
    elif baseline_sigma is not None and np.isfinite(baseline_sigma) and baseline_sigma > 0:
        sig = float(baseline_sigma)
    else:
        sig = maxent.estimate_noise(D, t_arr, t0)
    if not np.isfinite(sig) or sig <= 0:
        raise ValueError("noise level sigma must be positive")
    decades = np.log10(tau_grid[-1] / tau_grid[0])
    if nef >= 2.0 and decades > 0 and (n_taus - 1) / decades < 20.0:
        logger.warning(
            "MaxEnt with NEF=%g needs a dense lifetime grid (>= ~20 points per decade); "
            "the current grid has %.1f.",
            nef,
            (n_taus - 1) / decades,
        )

    prior = maxent.default_prior(
        D_fit, nef, n_points=n_taus if prior_norm == "per_point" else None
    )
    c0 = np.ones((Nd, 1), dtype=float)
    use_penalised_offset = bool(constant_offset and penalise_offset)
    if constant_offset and not use_penalised_offset:
        C_extra = c0 if C_ca is None else np.hstack([C_ca, c0])
    else:
        C_extra = C_ca
    C_me = np.hstack([C, c0]) if use_penalised_offset else C
    Aw = C_me / sig
    Dw = D_fit / sig
    Qm = None
    if C_extra is not None:
        Qm, _ = np.linalg.qr(C_extra / sig)
        Aw = Aw - Qm @ (Qm.T @ Aw)
        Dw = Dw - Qm @ (Qm.T @ Dw)
    mp = maxent.prepare_problem(Aw, Dw, prior)
    n_data = Nd * Np

    def scan_cb(k: int, total: int, msg: str) -> None:
        if callback is not None:
            callback(min(k, 99), 100, f"Alpha scan ({k}): {msg}")

    scan = None
    if method == "manual":
        alpha_b = float(alpha) / 2.0
    else:
        grid = None if alphas is None else np.asarray(alphas, dtype=float) / 2.0
        scan = maxent.scan_alpha(mp, grid, keep_solutions=average, callback=scan_cb)
        alpha_b = maxent.select_alpha(scan, method, n_data=n_data)
    if callback is not None:
        callback(99, 100, "Final MaxEnt solution")
    sol = maxent.solve(mp, alpha_b, tol_t=tol, maxiter=1000)
    if not sol.converged.all():
        logger.warning(
            "MaxEnt: %d of %d probe columns did not reach t <= %g (worst t = %.2g)",
            int((~sol.converged).sum()),
            Np,
            tol,
            float(sol.t.max()),
        )
    ev = maxent.evidence(mp, sol)
    posterior_std = np.sqrt(maxent.covariance_diag(mp, sol)[:n_taus, :].sum(axis=1))

    if average:
        h_full, _, _ = maxent.average_over_alpha(scan)
        entropy_val = float(maxent.entropy_s1(h_full, mp.m, axis=0).sum())
    else:
        h_full = sol.h
        entropy_val = float(sol.S.sum())
    h = h_full[:n_taus, :]
    offset_spectrum = None
    if use_penalised_offset:
        offset_spectrum = h_full[n_taus, :].copy()
        fit = C @ h + c0 @ offset_spectrum[None, :]
        if C_ca is not None:
            beta_ca, *_ = np.linalg.lstsq(C_ca, D_fit - fit, rcond=None)
            fit = fit + C_ca @ beta_ca
    else:
        fit = C @ h
        if C_extra is not None:
            beta, *_ = np.linalg.lstsq(C_extra, D_fit - fit, rcond=None)
            fit = fit + C_extra @ beta
            if constant_offset:
                offset_spectrum = beta[-1, :].copy()
    opt_R = D - fit
    chi2_red = float(np.sum(((D_fit - fit) / sig) ** 2) / n_data)

    bootstrap_std = None
    n_boot = int(n_bootstraps) if n_bootstraps else 0
    if 0 < n_boot <= 500:
        G = maxent.noise_response(mp, sol)[:, :n_taus, :]  # (Np, n_taus, Nd)
        rw = (D_fit - fit) / sig
        rng = np.random.default_rng()
        A_boots = []
        for b_i in range(n_boot):
            if callback is not None:
                callback(99, 100, f"Bootstrap resampling ({b_i + 1}/{n_boot})")
            dd = rw[rng.integers(0, Nd, size=Nd)]
            if Qm is not None:
                dd = dd - Qm @ (Qm.T @ dd)
            dh = np.einsum("jkd,dj->kj", G, dd)
            A_boots.append(np.sum(np.abs(h + dh), axis=1))
        bootstrap_std = np.std(np.array(A_boots), axis=0)

    S_map = h.T  # (Np, n_taus)
    detected_peaks = []
    if find_peaks:
        from scipy.signal import find_peaks as sc_find_peaks

        D_rms = np.sqrt(np.mean(S_map**2, axis=0))
        top = float(np.max(D_rms)) if np.max(D_rms) > 0 else 1.0
        p_indices, _ = sc_find_peaks(D_rms, prominence=0.05 * top)
        for idx_p in p_indices:
            detected_peaks.append(
                {"tau": float(tau_grid[idx_p]), "amplitude": float(D_rms[idx_p]), "index": int(idx_p)}
            )

    cite("skilling1984")
    cite("hobson1998")
    cite("kumar2001")
    cite("lorenzfonfria2006")
    cite("lorenzfonfria2007")
    cite("lorenzfonfria2007b")
    cite("bryan1990")
    if method in ("bayes", "manual"):
        cite("langowski1991")
    if method == "lcurve":
        cite("hansen1992")
    cite("gavish2014")

    if scan is not None:
        l_curve_pts = np.column_stack(
            [np.log10(np.maximum(scan.chi2(), 1e-300)), np.log10(np.maximum(-scan.S, 1e-300))]
        )
        lam_scan = 2.0 * scan.alphas
        gcv = maxent.gcv_scores(scan, n_data)
        log_ev = scan.log_post
    else:
        l_curve_pts = lam_scan = gcv = log_ev = None

    return LDAResult(
        tau_grid=tau_grid,
        S_map=S_map,
        alpha_opt=2.0 * alpha_b,
        penalty="maxent",
        alpha_method=method,
        l_curve_points=l_curve_pts,
        alphas=lam_scan,
        gcv_scores=gcv,
        residuals=opt_R,
        D_fit=fit,
        t=t_arr,
        probe=probe,
        irf_fwhm=irf_fwhm,
        t0=t0,
        svd_components=int(svd_components) if svd_components else 0,
        non_negative=False,
        coherent_artifact=C_ca is not None,
        constant_offset=bool(constant_offset),
        penalise_offset=use_penalised_offset,
        offset_spectrum=offset_spectrum,
        n_bootstraps=n_boot,
        bootstrap_std=bootstrap_std,
        posterior_std=posterior_std,
        alpha_averaged=bool(average),
        peaks=detected_peaks,
        delay_range=prob.delay_range,
        probe_range=prob.probe_range,
        units=units,
        regulariser="maxent",
        nef=float(nef),
        maxent_prior=prior_norm,
        sigma=sig,
        chi2_red=chi2_red,
        entropy=entropy_val,
        n_good=float(ev["n_good"].sum()),
        convergence=float(sol.t.max()),
        log_evidence=log_ev,
        settings={
            "detector": int(getattr(prob, "detector", 0) or 0),
            "data_type": getattr(prob, "meta", {}).get("data_type"),
        },
        source=getattr(prob, "source", None),
    )


def solve_lda(
    data,
    t=None,
    *,
    n_taus: int | None = None,
    points_per_decade: float | None = None,
    tau_range: tuple[float, float] | None = None,
    irf_fwhm: float | None = None,
    t0: float = 0.0,
    penalty: str = "d2",
    alpha: float | str = "auto",
    alpha_method: str | None = None,
    alphas: np.ndarray | None = None,
    detector: int = 0,
    coherent_artifact: bool = False,
    constant_offset: bool = False,
    penalise_offset: bool = False,
    svd_components: int = 0,
    non_negative: bool = False,
    n_bootstraps: int = 0,
    find_peaks: bool = False,
    delay_range: tuple[float, float] | None = None,
    probe_range: tuple[float, float] | None = None,
    regulariser: str = "tikhonov",
    nef: float = 2.0,
    sigma: float | None = None,
    maxent_tol: float = 1e-4,
    maxent_average: bool = False,
    maxent_prior: str = "per_point",
    callback: Callable[[int, int, str], None] | None = None,
) -> LDAResult:
    """Run Lifetime Density Analysis (LDA) on time-resolved data.

    Parameters
    ----------
    data : Dataset1D or array_like (Nd, Np)
        Data matrix or PyMORGAN dataset.
    t : array_like, optional
        Delay axis if data is plain arrays.
    n_taus : int, optional
        Explicit total number of log-spaced lifetimes in the grid. Overrides
        ``points_per_decade`` and is kept for backward compatibility. Mutually
        exclusive with ``points_per_decade``.
    points_per_decade : float, optional
        Density of the log-spaced lifetime grid. Defaults to ``20``, which also
        meets the MaxEnt ``nef >= 2`` requirement. The grid size is
        ``ceil(points_per_decade * log10(tau_max / tau_min)) + 1`` (minimum 10).
    tau_range : tuple of (tau_min, tau_max), optional
        Grid range. Defaults to [min_t/2, 5*max_t].
    irf_fwhm : float, optional
        Gaussian IRF width.
    t0 : float, default 0.0
        Time zero offset.
    penalty : {"d2", "d1", "ridge"}, default "d2"
        Tikhonov regularisation operator (ignored for ``regulariser="maxent"``).
    alpha : float or "auto"
        Regularisation parameter. If "auto", selected via `alpha_method`.  For
        ``regulariser="maxent"`` this is Lorenz-Fonfria & Kandori's ``lambda``.
    alpha_method : str, optional
        Method for auto-selecting alpha.  Tikhonov: ``"lcurve"`` (default), ``"gcv"``,
        ``"morozov"``.  MaxEnt: ``"bayes"`` (default), ``"lcurve"``, ``"gcv"``,
        ``"chi2"`` (alias ``"morozov"``), ``"gull"``.
    alphas : array_like, optional
        Array of candidate alpha values to scan (for MaxEnt: ``lambda`` values; by default
        the scan range is chosen automatically).
    detector : int, default 0
        Detector index if data has multiple detectors.
    coherent_artifact : bool, default False
        Include IRF and derivative basis columns at t0 to absorb solvent artefact.
    constant_offset : bool, default False
        Include a non-decaying constant offset spectrum ``a0`` (infinite-lifetime plateau).
    penalise_offset : bool, default False
        Regularise the constant offset alongside the lifetime grid (inside S1 for MaxEnt,
        or with a unit ridge penalty for Tikhonov). When ``False`` (default), ``a0`` is
        projected out unpenalised so it absorbs permanent asymptotes without distortion.
    svd_components : int, default 0
        Pre-filter raw data matrix using top K SVD components to suppress noise (0 = Off).
    non_negative : bool, default False
        Enforce non-negative amplitudes S >= 0 via regularised Non-Negative Least Squares (NNLS).
    n_bootstraps : int, default 0
        Number of Monte Carlo bootstrap iterations for confidence intervals on A(tau) (0 = Off).
    find_peaks : bool, default False
        Automatically locate major lifetime peak centroids from A(tau).
    delay_range : tuple of (float, float), optional
        Restricted delay window to fit.
    probe_range : tuple of (float, float), optional
        Restricted probe window to fit.
    regulariser : {"tikhonov", "maxent"}, default "tikhonov"
        ``"maxent"`` selects sign-unrestricted maximum-entropy regularisation (Hobson &
        Lasenby 1998; Lorenz-Fonfria & Kandori 2006, 2007; Bryan 1990): a single
        regularisation strength for all probes, amplitudes of either sign.
    nef : float, default 2.0
        MaxEnt only.  Nonlinearity enhancement factor: the entropy prior is
        ``M0 * 10**(-nef) / N_k`` for ``maxent_prior="per_point"`` (default) or
        ``M0 * 10**(-nef)`` for ``maxent_prior="per_probe"``, with
        ``M0 = max|D| - min|D|`` per probe.  0 for broad lifetime distributions,
        2-5 for narrow bands (needs a denser lifetime grid).
    sigma : float, optional
        MaxEnt only.  Standard deviation of the noise (weights the fit).  Estimated from the
        pre-``t0`` baseline, or from the singular-value spectrum, if omitted.
    maxent_tol : float, default 1e-4
        MaxEnt only.  Convergence threshold of Bryan's statistic ``t``.
    maxent_average : bool, default False
        MaxEnt with ``alpha_method="bayes"`` only.  Average the lifetime maps over the
        Bayesian posterior of ``lambda`` (Bryan 1990, sec. 2.5) instead of returning the
        mode.
    maxent_prior : {"per_point", "per_probe"}, default "per_point"
        MaxEnt only.  Scale ``M0 * 10**(-nef)`` by ``1 / N_k`` (``"per_point"``, default)
        so the total prior mass and selected ``lambda`` are invariant to lifetime grid
        density, or keep ``M0 * 10**(-nef)`` per grid cell (``"per_probe"``, legacy).
    callback : callable, optional
        Progress callback ``callback(current_step, total_steps, message)``.

    Returns
    -------
    LDAResult
    """
    from .engines import _as_problem

    regulariser = str(regulariser).lower()
    if regulariser not in ("tikhonov", "maxent"):
        raise ValueError(f"unknown regulariser {regulariser!r}; use 'tikhonov' or 'maxent'")
    if alpha_method is None:
        alpha_method = ("bayes" if maxent_average else "chi2") if regulariser == "maxent" else "lcurve"
    if regulariser == "tikhonov" and alpha_method not in ("lcurve", "gcv", "morozov", "manual"):
        raise ValueError(f"alpha_method {alpha_method!r} is only available for regulariser='maxent'")

    prob = _as_problem(
        data,
        t=t,
        detector=detector,
        delay_range=delay_range,
        probe_range=probe_range,
    )
    t_arr = prob.t
    D = prob.D
    Nd, Np = D.shape
    probe = prob.probe
    baseline_sig = _raw_baseline_sigma(data, t_arr, t0, detector, probe_range)

    # Optional SVD Noise Pre-Filtering
    if svd_components is not None and svd_components > 0:
        k_comp = min(int(svd_components), Nd, Np)
        U_svd, s_svd, Vt_svd = np.linalg.svd(D, full_matrices=False)
        D_fit = U_svd[:, :k_comp] @ np.diag(s_svd[:k_comp]) @ Vt_svd[:k_comp, :]
    else:
        D_fit = D

    if tau_range is None:
        t_pos = t_arr[t_arr > 0]
        t_min_pos = float(t_pos.min()) if len(t_pos) > 0 else 0.1
        t_max_pos = float(t_arr.max())
        tau_range = (max(0.01, t_min_pos * 0.5), t_max_pos * 5.0)

    if tau_range[0] <= 0 or tau_range[1] <= tau_range[0]:
        raise ValueError("tau_range must have 0 < tau_min < tau_max")

    if n_taus is not None and points_per_decade is not None:
        raise ValueError("give either n_taus or points_per_decade, not both")
    if n_taus is None:
        ppd = 20.0 if points_per_decade is None else float(points_per_decade)
        if not np.isfinite(ppd) or ppd <= 0:
            raise ValueError("points_per_decade must be positive")
        decades = float(np.log10(tau_range[1] / tau_range[0]))
        n_taus = max(10, int(np.ceil(ppd * decades - 1e-9)) + 1)
    n_taus = int(n_taus)

    tau_grid = np.geomspace(tau_range[0], tau_range[1], n_taus)

    # Build Parallel model concentration matrix for tau_grid
    model = ParallelModel(n_components=n_taus, fit_t0=False, fit_irf=False)
    C = model.concentrations(t_arr, taus=tau_grid, t0=t0, irf_fwhm=irf_fwhm, check_degenerate=False)  # (Nd, n_taus)

    extra_blocks = []
    C_ca_cols = None
    if coherent_artifact:
        from ..models.irf import coherent_artifact_basis

        fwhm_val = irf_fwhm if irf_fwhm is not None and irf_fwhm > 0 else 0.1
        C_ca_cols = coherent_artifact_basis(t_arr, t0=t0, fwhm=fwhm_val, orders=2)  # (Nd, 3)
        extra_blocks.append(C_ca_cols)

    offset_col_idx = None
    if constant_offset:
        offset_col_idx = n_taus + sum(blk.shape[1] for blk in extra_blocks)
        extra_blocks.append(np.ones((Nd, 1), dtype=float))

    if extra_blocks:
        C_fit = np.hstack([C, *extra_blocks])
        n_extra = C_fit.shape[1] - n_taus
    else:
        C_fit = C
        n_extra = 0

    if regulariser == "maxent":
        return _solve_lda_maxent(
            D=D,
            D_fit=D_fit,
            C=C,
            C_ca=C_ca_cols,
            tau_grid=tau_grid,
            t_arr=t_arr,
            probe=probe,
            prob=prob,
            alpha=alpha,
            alpha_method=alpha_method,
            alphas=alphas,
            nef=float(nef),
            sigma=sigma,
            baseline_sigma=baseline_sig,
            tol=float(maxent_tol),
            average=bool(maxent_average),
            prior_norm=maxent_prior,
            constant_offset=bool(constant_offset),
            penalise_offset=bool(penalise_offset),
            non_negative=non_negative,
            n_bootstraps=n_bootstraps,
            find_peaks=find_peaks,
            svd_components=svd_components,
            irf_fwhm=irf_fwhm,
            t0=t0,
            units=dict(getattr(data, "units", {}) or {}),
            callback=callback,
        )

    L = build_penalty_matrix(n_taus, penalty=penalty)  # (K, n_taus)
    if n_extra > 0:
        L_fit = np.hstack([L, np.zeros((L.shape[0], n_extra))])
        if offset_col_idx is not None and penalise_offset:
            r_off = np.zeros((1, n_taus + n_extra), dtype=float)
            r_off[0, offset_col_idx] = 1.0
            L_fit = np.vstack([L_fit, r_off])
    else:
        L_fit = L

    K_row = L_fit.shape[0]

    if alphas is None:
        alphas_scan = np.geomspace(1e-5, 1e2, 60)
    else:
        alphas_scan = np.asarray(alphas, dtype=float)

    log_residuals = []
    log_solution_norms = []
    gcv_scores = []
    solutions = []

    CtC = C_fit.T @ C_fit
    LtL = L_fit.T @ L_fit
    M_full = C_fit.shape[1]
    total_steps = len(alphas_scan) + (int(n_bootstraps) if n_bootstraps else 0)
    current_step = 0

    for a_val in alphas_scan:
        current_step += 1
        if callback is not None:
            callback(
                current_step,
                total_steps,
                f"Alpha scan ({current_step}/{len(alphas_scan)}): alpha = {a_val:.3g}",
            )

        # Build augmented system: [ C_fit ; a_val * L_fit ] S_full^T = [ D_fit ; 0 ]
        C_aug = np.vstack([C_fit, a_val * L_fit])  # (Nd + K_row, n_taus + n_extra)
        D_aug = np.vstack([D_fit, np.zeros((K_row, Np))])  # (Nd + K_row, Np)

        # Solve linear least squares S_full_T shape (n_taus + n_extra, Np)
        S_full_T, _, _, _ = np.linalg.lstsq(C_aug, D_aug, rcond=None)
        S_map = S_full_T[:n_taus, :].T  # (Np, n_taus) -> lifetime density grid only!
        solutions.append(S_map)

        # Residual R = D_fit - C_fit @ S_full_T
        R = D_fit - C_fit @ S_full_T
        res_norm = float(np.linalg.norm(R))
        sol_norm = float(np.linalg.norm(L @ S_full_T[:n_taus, :]))

        log_residuals.append(np.log10(max(res_norm, 1e-12)))
        log_solution_norms.append(np.log10(max(sol_norm, 1e-12)))

        # Generalized Cross-Validation (GCV) formula
        A_mat = CtC + (a_val**2) * LtL
        try:
            G_mat = np.linalg.solve(A_mat, np.eye(M_full))
            tr_H = float(np.trace(G_mat @ CtC))
        except np.linalg.LinAlgError:
            G_mat = np.linalg.pinv(A_mat)
            tr_H = float(np.trace(G_mat @ CtC))
        denom = max(1.0 - tr_H / Nd, 1e-4) ** 2
        gcv_score = (res_norm**2 / (Nd * Np)) / denom
        gcv_scores.append(gcv_score)

    log_residuals = np.asarray(log_residuals)
    log_solution_norms = np.asarray(log_solution_norms)
    gcv_scores = np.asarray(gcv_scores)

    if isinstance(alpha, (int, float)):
        chosen_idx = int(np.argmin(np.abs(alphas_scan - float(alpha))))
        alpha_opt = float(alpha)
        method_used = "manual"
    elif alpha_method == "gcv":
        chosen_idx = int(np.argmin(gcv_scores))
        alpha_opt = float(alphas_scan[chosen_idx])
        method_used = "gcv"
    elif alpha_method == "morozov":
        neg_mask = t_arr < t0
        if np.sum(neg_mask) >= 3:
            sigma_noise = float(np.std(D[neg_mask, :]))
        elif baseline_sig is not None and np.isfinite(baseline_sig) and baseline_sig > 0:
            sigma_noise = float(baseline_sig)
        else:
            sigma_noise = float(np.std(D - C @ solutions[0].T))
        target_res = sigma_noise * np.sqrt(Nd * Np)
        res_norms = 10**log_residuals
        chosen_idx = int(np.argmin(np.abs(res_norms - target_res)))
        alpha_opt = float(alphas_scan[chosen_idx])
        method_used = "morozov"
    else:  # lcurve
        chosen_idx = _find_l_curve_corner(log_residuals, log_solution_norms, alphas_scan)
        alpha_opt = float(alphas_scan[chosen_idx])
        method_used = "lcurve"

    # Re-solve optimal solution with Non-Negative constraint if requested
    C_aug_opt = np.vstack([C_fit, alpha_opt * L_fit])
    D_aug_opt = np.vstack([D_fit, np.zeros((K_row, Np))])

    if non_negative:
        if n_extra > 0:
            from scipy.optimize import lsq_linear

            lb = np.concatenate([np.zeros(n_taus), -np.full(n_extra, np.inf)])
            ub = np.full(n_taus + n_extra, np.inf)
            opt_S_full_T = np.zeros((C_fit.shape[1], Np))
            for j in range(Np):
                res_j = lsq_linear(C_aug_opt, D_aug_opt[:, j], bounds=(lb, ub))
                opt_S_full_T[:, j] = res_j.x
        else:
            from scipy.optimize import nnls

            opt_S_full_T = np.zeros((C_fit.shape[1], Np))
            for j in range(Np):
                sol_j, _ = nnls(C_aug_opt, D_aug_opt[:, j])
                opt_S_full_T[:, j] = sol_j
    else:
        opt_S_full_T, _, _, _ = np.linalg.lstsq(C_aug_opt, D_aug_opt, rcond=None)

    opt_S_map = opt_S_full_T[:n_taus, :].T
    fit_surface = C_fit @ opt_S_full_T
    opt_R = D - fit_surface
    offset_spectrum = opt_S_full_T[offset_col_idx, :].copy() if offset_col_idx is not None else None

    # Bootstrap Confidence Resampling
    bootstrap_std = None
    if n_bootstraps > 0 and n_bootstraps <= 500:
        A_boots = []
        for b_i in range(int(n_bootstraps)):
            current_step += 1
            if callback is not None:
                callback(
                    current_step,
                    total_steps,
                    f"Bootstrap resampling ({b_i + 1}/{n_bootstraps})",
                )
            boot_idx = np.random.choice(Nd, size=Nd, replace=True)
            D_boot = D_fit + opt_R[boot_idx, :]
            D_aug_b = np.vstack([D_boot, np.zeros((K_row, Np))])
            if non_negative:
                if n_extra > 0:
                    from scipy.optimize import lsq_linear

                    lb = np.concatenate([np.zeros(n_taus), -np.full(n_extra, np.inf)])
                    ub = np.full(n_taus + n_extra, np.inf)
                    S_b_T = np.zeros((C_fit.shape[1], Np))
                    for j in range(Np):
                        r_j = lsq_linear(C_aug_opt, D_aug_b[:, j], bounds=(lb, ub))
                        S_b_T[:, j] = r_j.x
                else:
                    from scipy.optimize import nnls

                    S_b_T = np.zeros((C_fit.shape[1], Np))
                    for j in range(Np):
                        s_j, _ = nnls(C_aug_opt, D_aug_b[:, j])
                        S_b_T[:, j] = s_j
            else:
                S_b_T, _, _, _ = np.linalg.lstsq(C_aug_opt, D_aug_b, rcond=None)
            S_map_b = S_b_T[:n_taus, :].T
            A_b = np.sum(np.abs(S_map_b), axis=0)
            A_boots.append(A_b)
        bootstrap_std = np.std(np.array(A_boots), axis=0)

    # Peak Centroid Auto-Detection
    detected_peaks = []
    if find_peaks:
        from scipy.signal import find_peaks as sc_find_peaks

        D_rms = np.sqrt(np.mean(opt_S_map**2, axis=0))
        top = float(np.max(D_rms)) if np.max(D_rms) > 0 else 1.0
        p_indices, _ = sc_find_peaks(D_rms, prominence=0.05 * top)
        for idx_p in p_indices:
            detected_peaks.append(
                {
                    "tau": float(tau_grid[idx_p]),
                    "amplitude": float(D_rms[idx_p]),
                    "index": int(idx_p),
                }
            )

    l_curve_pts = np.column_stack([log_residuals, log_solution_norms])
    units = dict(getattr(data, "units", {}) or {})

    cite("optimus2015")
    cite("dorlhiac2017")
    cite("steinbach2002")
    cite("buchli2013")
    cite("stock2018")
    if method_used == "lcurve":
        cite("hansen1992")

    return LDAResult(
        tau_grid=tau_grid,
        S_map=opt_S_map,
        alpha_opt=alpha_opt,
        penalty=penalty,
        alpha_method=method_used,
        l_curve_points=l_curve_pts,
        alphas=alphas_scan,
        gcv_scores=gcv_scores,
        residuals=opt_R,
        D_fit=fit_surface,
        t=t_arr,
        probe=probe,
        irf_fwhm=irf_fwhm,
        t0=t0,
        svd_components=int(svd_components) if svd_components else 0,
        non_negative=bool(non_negative),
        coherent_artifact=bool(coherent_artifact),
        constant_offset=bool(constant_offset),
        penalise_offset=bool(constant_offset and penalise_offset),
        offset_spectrum=offset_spectrum,
        n_bootstraps=int(n_bootstraps) if n_bootstraps else 0,
        bootstrap_std=bootstrap_std,
        peaks=detected_peaks,
        delay_range=prob.delay_range,
        probe_range=prob.probe_range,
        units=units,
        settings={
            "detector": int(getattr(prob, "detector", 0) or 0),
            "data_type": getattr(prob, "meta", {}).get("data_type"),
        },
        source=getattr(prob, "source", None),
    )
