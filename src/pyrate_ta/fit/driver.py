"""The shared fit driver: packing, masks, bounds, solver, convergence report.

One driver serves every engine. It owns:

* the free/fixed split -- fixed parameters never reach the optimiser, and come
  back flagged rather than with a small uncertainty that could be mistaken for
  precision;
* the bounds, and the method that can honour them;
* the variable-projection cost function (:mod:`pyrate_ta.fit.varpro`) with the
  weights and statistic from :mod:`pyrate_ta.fit.cost`;
* the convergence report. **Exceeding the iteration cap is a non-convergence**,
  never a result: the outcome carries ``converged = False`` and a warning is
  logged, so nothing downstream can mistake it for a fit.

The driver is headless: no Qt, no widgets. Progress is reported through a plain
callback, which the GUI adapts to a progress dialog.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..cite import cite
from ..log import get_logger
from . import varpro
from .cost import FitStatistic, Weights, build_weights, fit_statistic, residual_vector

logger = get_logger(__name__)

# ``lm`` cannot honour bounds; the bounded methods are the other two.
_BOUNDED_METHODS = ("trf", "dogbox")


@dataclass
class FitReport:
    """What the optimiser did, in enough detail to judge the result."""

    converged: bool
    status: int
    message: str
    n_evaluations: int
    n_jacobian: int
    cost: float
    optimality: float
    method: str
    max_iterations: int
    at_bounds: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        head = "converged" if self.converged else "DID NOT CONVERGE"
        return (
            f"{head} ({self.method}, status {self.status}): {self.message} "
            f"[{self.n_evaluations} evaluations]"
        )


@dataclass
class FitOutcome:
    """Raw output of one driver run.

    Phase 4 wraps this in the public result objects (``GlobalFit`` and friends)
    together with the reproducibility payload; it is kept separate so the
    driver stays independent of the result classes.
    """

    params: np.ndarray
    param_names: list[str]
    fixed: np.ndarray
    S: np.ndarray
    R: np.ndarray
    statistic: FitStatistic
    report: FitReport
    weights: Weights
    jacobian: np.ndarray | None = None
    initial_params: np.ndarray | None = None
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    solve_result: Any = None

    @property
    def converged(self) -> bool:
        return self.report.converged


def _resolve_fixed(model, fixed, all_names: list[str] | None = None) -> np.ndarray:
    """Normalise the fixed/free mask to a boolean array of length ``len(all_names)``."""
    names = list(model.param_names() if all_names is None else all_names)
    n = len(names)
    if fixed is None:
        return np.zeros(n, dtype=bool)
    fixed = np.asarray(fixed)
    if fixed.dtype.kind in "US":  # names
        unknown = set(np.atleast_1d(fixed).tolist()) - set(names)
        if unknown:
            raise ValueError(f"unknown parameter name(s) to fix: {sorted(unknown)}")
        return np.array([name in set(fixed.tolist()) for name in names], dtype=bool)
    fixed = fixed.astype(bool).ravel()
    if fixed.size in (model.n_lifetimes, model.n_params) and fixed.size < n:
        pad = np.zeros(n - fixed.size, dtype=bool)
        logger.debug(
            "fixed mask covers %d parameter(s); %s taken as free",
            fixed.size,
            ", ".join(names[fixed.size :]),
        )
        return np.concatenate([fixed, pad])
    if fixed.size != n:
        raise ValueError(
            f"fixed mask has {fixed.size} entries, expected {n} ({', '.join(names)})"
        )
    return fixed


def _resolve_bounds(
    model,
    t: np.ndarray,
    bounds: Any,
    all_names: list[str],
    warp_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    lo_def, hi_def = model.default_bounds(t)
    if warp_bounds is not None and warp_bounds[0].size > 0:
        lo_def = np.concatenate([lo_def, warp_bounds[0]])
        hi_def = np.concatenate([hi_def, warp_bounds[1]])
    if bounds is None:
        return lo_def, hi_def
    if isinstance(bounds, dict):
        lo = lo_def.copy()
        hi = hi_def.copy()
        name_to_idx = {name: i for i, name in enumerate(all_names)}
        for k, pair in bounds.items():
            if k not in name_to_idx:
                raise ValueError(f"Unknown parameter {k!r} in bounds; available: {all_names}")
            idx = name_to_idx[k]
            lo[idx], hi[idx] = float(pair[0]), float(pair[1])
        return lo, hi
    b0 = np.atleast_1d(np.asarray(bounds[0], dtype=float)).ravel()
    b1 = np.atleast_1d(np.asarray(bounds[1], dtype=float)).ravel()
    if b0.size != b1.size:
        raise ValueError(f"bounds lower ({b0.size}) and upper ({b1.size}) lengths differ")
    if b0.size == len(all_names):
        return b0.copy(), b1.copy()
    if b0.size in (model.n_lifetimes, model.n_params) and b0.size < len(all_names):
        lo = lo_def.copy()
        hi = hi_def.copy()
        lo[: b0.size] = b0
        hi[: b0.size] = b1
        return lo, hi
    raise ValueError(
        f"bounds vector length {b0.size} does not match {len(all_names)} ({all_names})"
    )


def _bounds_hit(params, lo, hi, fixed, names, rtol: float = 1e-6) -> list[str]:
    """Names of free parameters resting on a finite bound."""
    hits = []
    for i, name in enumerate(names):
        if fixed[i]:
            continue
        for bound in (lo[i], hi[i]):
            if not np.isfinite(bound):
                continue
            scale = max(abs(bound), 1.0)
            if abs(params[i] - bound) <= rtol * scale:
                hits.append(name)
                break
    return hits


def run_fit(
    model,
    t,
    D,
    *,
    sigma=None,
    use_weights: bool = False,
    noise_source: str | None = None,
    p0=None,
    fixed=None,
    bounds=None,
    method: str | None = None,
    max_iterations: int | None = None,
    ftol: float | None = None,
    xtol: float | None = None,
    sign_mask=None,
    gsb_constraint=None,
    spectral_constraints=None,
    gs_spectrum=None,
    gs_scale=None,
    gs_stoichiometry=None,
    callback: Callable[[int, np.ndarray, float], None] | None = None,
    **model_kwargs: Any,
) -> FitOutcome:
    """Fit one detector's data with variable projection.

    Parameters
    ----------
    model : KineticModel
        Supplies ``C(t)``, the parameter layout, the bounds and the initial
        guess.
    t : array_like, shape ``(Nd,)``
        Delays, in the dataset's time unit.
    D : array_like, shape ``(Nd, Np)``
        Data for **one** detector, in mOD.
    sigma : array_like, optional
        Per-point noise, same shape as ``D``.
    use_weights : bool
        Weight the residuals by ``1/sigma``; raises when no ``sigma`` is
        available (see :mod:`pyrate_ta.fit.cost`).
    p0 : array_like, optional
        Initial parameter vector. Defaults to ``model.initial_guess(t)``.
    fixed : array_like of bool or str, optional
        Parameters held at their initial value, by mask or by name.
    bounds : tuple, optional
        ``(lower, upper)``; defaults to ``model.default_bounds(t)``.
    method : str, optional
        ``"trf"`` (default), ``"dogbox"`` or ``"lm"``. ``lm`` ignores bounds and
        is refused when finite bounds are present, rather than silently
        dropping them.
    max_iterations, ftol, xtol : optional
        Solver limits; default to the active :class:`pyrate.Settings`.
    callback : callable, optional
        ``callback(n_eval, params, cost)``, called on each residual evaluation.
        Progress reporting never touches widgets from here.

    Returns
    -------
    FitOutcome
    """
    from scipy.optimize import least_squares

    from ..settings import get_settings

    s = get_settings()
    method = method or "trf"
    max_iterations = int(s.max_iterations if max_iterations is None else max_iterations)
    ftol = float(s.ftol if ftol is None else ftol)
    xtol = float(s.xtol if xtol is None else xtol)

    t = np.atleast_1d(np.asarray(t, dtype=float)).ravel()
    D = np.atleast_2d(np.asarray(D, dtype=float))
    if D.shape[0] != t.size:
        raise ValueError(f"D has {D.shape[0]} delays but t has {t.size}")
    if D.ndim != 2:
        raise ValueError("D must be a single detector slice, shape [Ndelays x Npixels]")

    weights = build_weights(
        D, sigma, use_weights=use_weights, source=noise_source if use_weights else None
    )

    base_names = model.param_names()
    n_base = len(base_names)
    warp_names = spectral_constraints.warp_param_names() if spectral_constraints is not None else []
    n_warp = len(warp_names)
    names = base_names + warp_names

    fixed_mask = _resolve_fixed(model, fixed, names)
    p_base = np.asarray(model.initial_guess(t) if p0 is None else p0, dtype=float).ravel()
    if n_warp > 0:
        if p_base.size == n_base:
            p_full = np.concatenate([p_base, spectral_constraints.warp_p0()])
        elif p_base.size == len(names):
            p_full = p_base.copy()
        else:
            raise ValueError(f"p0 has {p_base.size} entries, expected {n_base} or {len(names)}")
        warp_b = spectral_constraints.warp_bounds()
    else:
        if p_base.size != len(names):
            raise ValueError(f"p0 has {p_base.size} entries, expected {len(names)}")
        p_full = p_base.copy()
        warp_b = None
    p_initial = p_full.copy()

    lo, hi = _resolve_bounds(model, t, bounds, names, warp_bounds=warp_b)
    # ``inf`` is a legitimate lifetime (the non-decaying component) and is not
    # a bound violation, so it is exempt from this check.
    finite_p = np.isfinite(p_full)
    if np.any(p_full[finite_p] < lo[finite_p]) or np.any(p_full[finite_p] > hi[finite_p]):
        raise ValueError("the initial parameters lie outside the bounds")

    # An infinite lifetime is the non-decaying (offset) component: its rate is
    # zero and there is nothing for an optimiser to vary, so it is fixed
    # automatically rather than handed to the solver as an infinite start value.
    infinite = ~np.isfinite(p_full)
    if np.any(infinite & ~fixed_mask):
        held = [names[i] for i in np.flatnonzero(infinite & ~fixed_mask)]
        logger.info(
            "Non-decaying component(s) %s: an infinite lifetime is held fixed (rate = 0).",
            ", ".join(held),
        )
        fixed_mask = fixed_mask | infinite

    free = ~fixed_mask
    if not np.any(free):
        raise ValueError("every parameter is fixed; there is nothing to fit")

    bounded = bool(np.any(np.isfinite(lo[free])) or np.any(np.isfinite(hi[free])))
    if method not in _BOUNDED_METHODS and bounded:
        raise ValueError(
            f"method {method!r} cannot honour bounds; use one of {_BOUNDED_METHODS} "
            "or pass bounds=(-inf, inf) explicitly."
        )

    use_general_solver = (
        spectral_constraints is not None and spectral_constraints.has_constraints
    )

    def _project_amplitudes(
        C_mat,
        warp_vec=None,
        *,
        compute_cov: bool = False,
        dof: int | None = None,
        warn_rank_deficient: bool = True,
    ):
        if use_general_solver:
            from .spectral_constraints import solve_amplitudes_general

            ref_vecs, gs_warped = spectral_constraints.evaluate_references(warp_vec)
            gs_eff = gs_warped if gs_warped is not None else gs_spectrum
            return solve_amplitudes_general(
                C_mat,
                D,
                weights.w,
                constraints=spectral_constraints,
                ref_vectors=ref_vecs,
                sign_mask=sign_mask,
                gsb_constraint=gsb_constraint,
                gs_spectrum=gs_eff,
                gs_scale=gs_scale,
                gs_stoichiometry=gs_stoichiometry,
                n_kinetic=int(model.n_components),
                compute_cov=compute_cov,
                dof=dof,
                warn_rank_deficient=warn_rank_deficient,
            )
        if gsb_constraint is not None:
            from .constrained import solve_amplitudes_gsb_constrained

            S_mat, R_mat, _ = solve_amplitudes_gsb_constrained(
                C_mat, D, gsb_constraint, weights=weights.w, sign_mask=sign_mask
            )
            return S_mat, R_mat
        if sign_mask is not None:
            from .constrained import solve_amplitudes_constrained

            mask_arr = np.asarray(sign_mask, dtype=int).ravel()
            if mask_arr.size < C_mat.shape[1]:
                # Pad unconstrained (0) for coherent-artefact columns
                pad = np.zeros(C_mat.shape[1] - mask_arr.size, dtype=int)
                mask_arr = np.concatenate([mask_arr, pad])
            S_mat = solve_amplitudes_constrained(C_mat, D, weights.w, sign_mask=mask_arr)
            return S_mat, D - C_mat @ S_mat.T
        return varpro.project(C_mat, D, weights.w, warn_rank_deficient=warn_rank_deficient)

    n_eval = 0

    def residuals(p_free):
        nonlocal n_eval
        p = p_full.copy()
        p[free] = p_free
        C = model.concentrations(t, p[:n_base], check_degenerate=False)
        warp_vec = p[n_base:] if n_warp > 0 else None
        out = _project_amplitudes(C, warp_vec, warn_rank_deficient=False)
        R = out.R if use_general_solver else out[1]
        vec = residual_vector(R, weights)
        n_eval += 1
        if callback is not None:
            callback(n_eval, p, 0.5 * float(np.dot(vec, vec)))
        return vec

    kwargs = {"ftol": ftol, "xtol": xtol, "max_nfev": max_iterations, "method": method}
    if method in _BOUNDED_METHODS:
        kwargs["bounds"] = (lo[free], hi[free])

    sol = least_squares(residuals, p_full[free], **kwargs)

    p_full[free] = sol.x
    C = model.concentrations(t, p_full[:n_base])
    warp_final = p_full[n_base:] if n_warp > 0 else None
    n_nl_free = int(np.count_nonzero(free))
    if use_general_solver:
        solve_res = _project_amplitudes(C, warp_final, compute_cov=False)
        n_amps_final = int(solve_res.n_amplitudes)
        dof_final = max(int(weights.n_points) - n_nl_free - n_amps_final, 1)
        solve_res = _project_amplitudes(
            C, warp_final, compute_cov=True, dof=dof_final, warn_rank_deficient=True
        )
        S, R = solve_res.S, solve_res.R
    else:
        solve_res = None
        S, R = _project_amplitudes(C)
        n_amps_final = int(S.size)
    stat = fit_statistic(
        R,
        weights,
        n_nonlinear=n_nl_free,
        n_amplitudes=n_amps_final,
    )

    converged = bool(sol.success) and sol.status > 0
    at_bounds = _bounds_hit(p_full, lo, hi, fixed_mask, names)
    report = FitReport(
        converged=converged,
        status=int(sol.status),
        message=str(sol.message),
        n_evaluations=int(sol.nfev),
        n_jacobian=int(getattr(sol, "njev", 0) or 0),
        cost=float(sol.cost),
        optimality=float(sol.optimality),
        method=method,
        max_iterations=max_iterations,
        at_bounds=at_bounds,
    )

    if not converged:
        logger.warning(
            "Fit did not converge (status %d): %s. The parameters below are the last "
            "trial values, not a result.",
            sol.status,
            sol.message,
        )
    else:
        logger.info("Fit %s; %s", report, stat)
        cite("vanstokkum2004")
    if at_bounds:
        logger.warning(
            "Parameter(s) resting on a bound: %s. A bounded optimum is a constraint, "
            "not an optimum.",
            ", ".join(at_bounds),
        )

    return FitOutcome(
        params=p_full,
        param_names=names,
        fixed=fixed_mask,
        S=S,
        R=R,
        statistic=stat,
        report=report,
        weights=weights,
        jacobian=np.asarray(sol.jac) if getattr(sol, "jac", None) is not None else None,
        initial_params=p_initial,
        bounds=(lo, hi),
        solve_result=solve_res,
    )
