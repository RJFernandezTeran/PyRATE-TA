"""The three fitting engines, and the result they build.

``fit_kinetics``
    One or a few traces, multi-exponential.
``fit_global``
    Every probe pixel at once with shared lifetimes; DAS or EAS.
``fit_target``
    The same over a compartmental K-matrix scheme; SAS.

All three take either a :class:`pymorgan.Dataset1D` or plain arrays, run
headlessly (no ``QApplication``), and return a result object from
:mod:`pyrate_ta.results` carrying the lifetimes *with* their uncertainties and
fixed/free flags.

Component ordering
------------------
Variable projection sees only the column space of ``C``, so permuting the
lifetimes fits equally well and the optimiser's ordering depends on the initial
guess. For **parallel and sequential** models the components are therefore
sorted by lifetime on output, the spectra permuted to match, and the fact
recorded on the result (``sorted_by_lifetime``). A **target** model is left
exactly as fitted: its compartments are defined by the scheme, and reordering
them would misrepresent it.
"""

from __future__ import annotations

import numpy as np

from ..cite import cite
from ..log import get_logger, log_run_header
from ..results.fits import GlobalFit, KineticFit, TargetFit, covariance_from_jacobian
from . import varpro
from .driver import run_fit
from .prepare import is_dataset, prepare

logger = get_logger(__name__)


def _uncertainties(model, outcome):
    """1-sigma errors for every parameter; ``nan`` for the fixed ones."""
    n = len(outcome.param_names)
    err = np.full(n, np.nan)
    free = ~outcome.fixed
    if outcome.jacobian is None or not np.any(free):
        return err, None

    from .cost import residual_vector

    resid = residual_vector(outcome.R, outcome.weights)
    cov = covariance_from_jacobian(
        outcome.jacobian,
        resid,
        weighted=outcome.weights.weighted,
        dof=max(outcome.statistic.dof, 1),
    )
    if cov is None:
        return err, None
    var = np.diag(cov)
    with np.errstate(invalid="ignore"):
        err[free] = np.sqrt(np.where(var >= 0, var, np.nan))
    return err, cov


def _sort_components(model, taus, tau_err, is_fixed, t, D, weights):
    """Order the components by lifetime and rebuild ``C`` and ``S`` to match.

    ``C`` and the spectra are recomputed rather than merely permuted, so the
    reported lifetimes, concentration profiles and spectra stay mutually
    consistent -- a permuted lifetime vector with an unpermuted ``C`` would be
    a silently wrong result.
    """
    order = np.argsort(np.where(np.isfinite(taus), taus, np.inf), kind="stable")
    if np.array_equal(order, np.arange(taus.size)):
        return taus, tau_err, is_fixed, None
    return taus[order], tau_err[order], is_fixed[order], order


def _finalise(
    model,
    outcome,
    problem,
    *,
    result_class=KineticFit,
    sort: bool,
    extra: dict | None = None,
):
    """Turn a :class:`~pyrate_ta.fit.driver.FitOutcome` into a result object."""
    err, cov = _uncertainties(model, outcome)
    n_base = int(model.n_params)
    taus, t0, irf = model.unpack(outcome.params[:n_base])
    tau_err = err[: model.n_lifetimes]
    is_fixed = np.asarray(outcome.fixed[: model.n_lifetimes], dtype=bool)

    idx = model.n_lifetimes
    t0_err = float(err[idx]) if model.fit_t0 else None
    if model.fit_t0:
        idx += 1
    irf_err = float(err[idx]) if model.fit_irf else None

    warp_params = outcome.params[n_base:] if len(outcome.params) > n_base else np.zeros(0, dtype=float)
    warp_errs = err[n_base:] if len(err) > n_base else np.zeros(0, dtype=float)

    extra_dict = dict(extra or {})
    sign_mask = extra_dict.pop("sign_mask", None)
    ground_state = extra_dict.pop("ground_state", None)
    em_spectrum = extra_dict.pop("em_spectrum", None)
    gs_scale = extra_dict.pop("gs_scale", "auto")
    gs_stoichiometry = extra_dict.pop("gs_stoichiometry", None)
    emissive_mask = extra_dict.pop("emissive_mask", None)
    gs_method = extra_dict.pop("gs_method", "positivity")
    clip_negative = bool(extra_dict.pop("clip_negative", False))
    gsb_constraint = extra_dict.pop("gsb_constraint", None)
    allow_das = bool(extra_dict.pop("allow_das", False))
    constraints = extra_dict.pop("spectral_constraints", None)

    has_constraints = bool(
        (constraints is not None and constraints.has_constraints)
        or (gsb_constraint is not None)
        or (sign_mask is not None)
    )
    eff_sort = bool(sort) and not has_constraints

    permutation = None
    if eff_sort:
        taus, tau_err, is_fixed, permutation = _sort_components(
            model, np.asarray(taus, dtype=float), tau_err, is_fixed, problem.t, problem.D, outcome
        )

    C = model.concentrations(problem.t, taus=taus, t0=t0, irf_fwhm=irf)

    solve_res = getattr(outcome, "solve_result", None)
    if solve_res is not None and permutation is None:
        S, R = solve_res.S, solve_res.R
    elif constraints is not None and constraints.has_constraints:
        from .spectral_constraints import solve_amplitudes_general

        ref_vecs, gs_warped = constraints.evaluate_references(warp_params)
        gs_eff = gs_warped if gs_warped is not None else ground_state
        solve_res = solve_amplitudes_general(
            C,
            problem.D,
            outcome.weights.w,
            constraints=constraints,
            ref_vectors=ref_vecs,
            sign_mask=sign_mask,
            gsb_constraint=gsb_constraint,
            gs_spectrum=gs_eff,
            gs_scale=gs_scale,
            gs_stoichiometry=gs_stoichiometry,
            n_kinetic=int(model.n_components),
            compute_cov=True,
            dof=max(outcome.statistic.dof, 1),
        )
        S, R = solve_res.S, solve_res.R
    elif gsb_constraint is not None:
        from .constrained import solve_amplitudes_gsb_constrained

        S, R, _ = solve_amplitudes_gsb_constrained(
            C, problem.D, gsb_constraint, weights=outcome.weights.w, sign_mask=sign_mask
        )
    elif sign_mask is not None:
        from .constrained import solve_amplitudes_constrained

        mask_arr = np.asarray(sign_mask, dtype=int).ravel()
        if mask_arr.size < C.shape[1]:
            mask_arr = np.concatenate([mask_arr, np.zeros(C.shape[1] - mask_arr.size, dtype=int)])
        S = solve_amplitudes_constrained(C, problem.D, outcome.weights.w, sign_mask=mask_arr)
        R = problem.D - C @ S.T
    else:
        S, R = varpro.project(C, problem.D, outcome.weights.w)

    if permutation is not None:
        logger.info("Components sorted by lifetime; spectra reordered to match.")

    res_extra = extra_dict
    if constraints is not None and constraints.has_constraints and solve_res is not None:
        from .spectral_constraints import build_fixed_spectra_info

        fs_info = build_fixed_spectra_info(
            constraints, solve_res, warp_params=warp_params, warp_errs=warp_errs
        )
        if fs_info is not None:
            res_extra["fixed_spectra_info"] = fs_info
            res_extra["reference_spectra"] = {
                int(k): (pref.x_raw.copy(), pref.y_raw.copy())
                for k, pref in constraints.references.items()
            }
        if constraints.zero_windows:
            res_extra["zero_windows"] = {int(k): list(v) for k, v in constraints.zero_windows.items()}
        if constraints.sign_mask is not None:
            res_extra["sign_mask"] = constraints.sign_mask.copy()
    elif sign_mask is not None:
        res_extra["sign_mask"] = np.asarray(sign_mask, dtype=int).ravel()

    gs_for_recovery = ground_state
    if constraints is not None and constraints.warp_slots:
        _, gs_warped = constraints.evaluate_references(warp_params)
        if gs_warped is not None:
            gs_for_recovery = gs_warped

    if gs_for_recovery is not None or em_spectrum is not None:
        from .groundstate import compute_absolute_spectra

        n_kin = int(model.n_components)
        S_kin = np.asarray(S, dtype=float)[:, :n_kin]
        gs_arr = None if gs_for_recovery is None else np.asarray(gs_for_recovery, dtype=float)
        em_arr = None if em_spectrum is None else np.asarray(em_spectrum, dtype=float)
        bleach_res = compute_absolute_spectra(
            S_kin,
            gs_spectrum=gs_arr,
            f=gs_stoichiometry,
            gs_scale=gs_scale,
            em_spectrum=em_arr,
            probe=problem.probe,
            probe_unit=problem.probe_unit,
            emissive_mask=emissive_mask,
            method=gs_method,
            clip_negative=clip_negative,
            model_type=str(model.model_type),
            allow_das=allow_das,
        )
        res_extra.update(
            {
                "S_abs": bleach_res.S_abs,
                "gs_scale": bleach_res.gs_scale,
                "em_scale": bleach_res.em_scale,
                "a_min": bleach_res.a_min,
                "a_max": bleach_res.a_max,
                "gs_source": "supplied",
                "gs_stoichiometry": bleach_res.f,
                "bleach_method": bleach_res.method,
            }
        )

    result = result_class(
        taus=np.asarray(taus, dtype=float),
        tau_err=np.asarray(tau_err, dtype=float),
        is_fixed=is_fixed,
        S=S,
        R=R,
        C=C,
        model_type=str(model.model_type),
        t=problem.t,
        probe=problem.probe,
        t0=float(t0),
        t0_err=t0_err,
        irf_fwhm=None if irf is None else float(irf),
        irf_err=irf_err,
        statistic=outcome.statistic,
        report=outcome.report,
        weights=outcome.weights,
        param_names=outcome.param_names,
        initial_params=outcome.initial_params,
        bounds=outcome.bounds,
        covariance=cov,
        n_components=int(model.n_components),
        n_artifact=int(model.n_artifact),
        delay_range=problem.delay_range,
        probe_range=problem.probe_range,
        t_min=problem.t_min,
        detector=problem.detector,
        source=problem.source,
        sorted_by_lifetime=permutation is not None,
        permutation=permutation,
        settings={
            "noise_source": problem.noise_source,
            "time_unit": problem.time_unit,
            "probe_unit": problem.probe_unit,
            "probe_label": problem.probe_label,
            "signal_unit": problem.signal_unit,
            "data_type": problem.meta.get("data_type"),
            **({"constrain_esa_positive": True} if gsb_constraint is not None else {}),
        },
        **res_extra,
    )
    result.log_summary()
    return result


def _as_problem(
    data,
    t=None,
    *,
    probe=None,
    detector=0,
    delay_range=None,
    probe_range=None,
    t_min=None,
    need_noise=False,
    sigma=None,
):
    """Accept a dataset or plain arrays and return a :class:`ProblemData`."""
    from .prepare import ProblemData

    if is_dataset(data):
        return prepare(
            data,
            detector=detector,
            delay_range=delay_range,
            probe_range=probe_range,
            t_min=t_min,
            need_noise=need_noise,
        )
    if t is None:
        raise ValueError("plain-array input needs the delay axis: fit_global(t, D, ...)")
    # ``data`` is D here; the argument order mirrors the dataset call.
    D = np.atleast_2d(np.asarray(data, dtype=float))
    t_arr = np.asarray(t, dtype=float).ravel()
    keep = np.ones(t_arr.size, dtype=bool)
    eff_delay_range = delay_range
    if eff_delay_range is None:
        from ..settings import get_settings

        eff_delay_range = get_settings().time_limits

    if eff_delay_range is not None:
        t_lo = float(np.nanmin(t_arr)) if eff_delay_range[0] is None else float(eff_delay_range[0])
        t_hi = float(np.nanmax(t_arr)) if eff_delay_range[1] is None else float(eff_delay_range[1])
        keep &= (t_arr >= t_lo) & (t_arr <= t_hi)
    if t_min is not None:
        keep &= t_arr >= float(t_min)
    sig = None if sigma is None else np.atleast_2d(np.asarray(sigma, dtype=float))[keep]
    D_sub = D[keep]

    p_arr = None
    p_range_out = None
    if probe is not None:
        p_arr = np.atleast_1d(np.asarray(probe, dtype=float)).ravel()
        if p_arr.size != D_sub.shape[1]:
            raise ValueError(
                f"probe length ({p_arr.size}) does not match data pixels ({D_sub.shape[1]})"
            )
        if probe_range is not None:
            p_lo, p_hi = sorted((float(probe_range[0]), float(probe_range[1])))
            keep_p = (p_arr >= p_lo) & (p_arr <= p_hi)
            if not np.any(keep_p):
                raise ValueError("the requested probe_range contains no pixels")
            p_arr = p_arr[keep_p]
            D_sub = D_sub[:, keep_p]
            if sig is not None:
                sig = sig[:, keep_p]
        p_range_out = (float(p_arr.min()), float(p_arr.max()))

    return ProblemData(
        t=t_arr[keep],
        D=D_sub,
        sigma=sig,
        probe=p_arr,
        delay_range=(float(t_arr[keep].min()), float(t_arr[keep].max())),
        probe_range=p_range_out,
        t_min=None if t_min is None else float(t_min),
        detector=int(detector),
    )


def _align_spectrum_to_problem(spec, data, problem):
    """Align an optional 1D reference spectrum to ``problem.probe``."""
    if spec is None:
        return None
    arr = np.asarray(spec, dtype=float).ravel()
    if problem.probe is None or arr.size == problem.probe.size:
        return arr
    if is_dataset(data):
        full_probe = np.asarray(data.probe, dtype=float).ravel()
        if arr.size == full_probe.size:
            order = np.argsort(full_probe)
            return np.interp(
                problem.probe, full_probe[order], arr[order], left=0.0, right=0.0
            )
    raise ValueError(
        f"Reference spectrum length ({arr.size}) does not match fitted probe length ({problem.probe.size})"
    )


def _prepare_gsb_and_constraints(
    model,
    data,
    problem,
    *,
    fixed_spectra=None,
    zero_windows=None,
    sign_mask=None,
    ground_state=None,
    em_spectrum=None,
    gs_scale="auto",
    gs_stoichiometry=None,
    emissive_mask=None,
    gs_method: str = "positivity",
    constrain_esa_positive: bool = False,
    clip_negative: bool = False,
    allow_das: bool = False,
):
    """Build driver constraint kwargs and ``_finalise`` extra payload."""
    from .spectral_constraints import resolve_spectral_constraints

    gs_aligned = _align_spectrum_to_problem(ground_state, data, problem)
    em_aligned = _align_spectrum_to_problem(em_spectrum, data, problem)

    constraints = resolve_spectral_constraints(
        species_labels=model.species_labels(),
        target_probe=problem.probe,
        fixed_spectra=fixed_spectra,
        zero_windows=zero_windows,
        sign_mask=sign_mask,
        raw_dataset=data,
        gs_spectrum=gs_aligned,
        n_pixels=problem.D.shape[1],
    )

    gsb_constraint = None
    if constrain_esa_positive:
        if str(model.model_type).strip().lower().startswith("parallel") and not allow_das:
            raise ValueError(
                "constrain_esa_positive=True applies to species spectra (Sequential/Target), not Parallel DAS."
            )
        if gs_aligned is None:
            raise ValueError("constrain_esa_positive=True requires ground_state to be provided.")
        if gs_scale is None or isinstance(gs_scale, str) or np.ndim(gs_scale) != 0:
            raise ValueError(
                "constrain_esa_positive=True requires a fixed numeric scalar gs_scale "
                "(e.g. from actinometry or an initial estimate)."
            )
        alpha = float(gs_scale)
        if alpha < 0 or not np.isfinite(alpha):
            raise ValueError(f"gs_scale must be finite and >= 0, got {gs_scale!r}")

        from .constrained import GSBConstraint

        gsb_constraint = GSBConstraint(
            gs_spectrum=gs_aligned,
            alpha=alpha,
            f=gs_stoichiometry,
            n_artifact=int(model.n_artifact),
        )
    elif (
        any(p.kind == "absorption" for p in constraints.references.values())
        and gs_aligned is not None
        and np.any(np.maximum(0.0, gs_aligned) > 0)
    ):
        if gs_scale is None or isinstance(gs_scale, str) or np.ndim(gs_scale) != 0:
            raise ValueError(
                "ReferenceSpectrumSpec(..., kind='absorption') with a non-zero ground_state "
                "requires a numeric scalar gs_scale (or use kind='difference')."
            )
        alpha = float(gs_scale)
        if alpha < 0 or not np.isfinite(alpha):
            raise ValueError(f"gs_scale must be finite and >= 0, got {gs_scale!r}")

    eff_sign = constraints.sign_mask if constraints.sign_mask is not None else sign_mask
    driver_constraints = {
        "sign_mask": eff_sign,
        "gsb_constraint": gsb_constraint,
        "spectral_constraints": constraints,
        "gs_spectrum": gs_aligned,
        "gs_scale": gs_scale,
        "gs_stoichiometry": gs_stoichiometry,
    }
    finalise_extra = {
        "sign_mask": eff_sign,
        "gsb_constraint": gsb_constraint,
        "spectral_constraints": constraints,
        "ground_state": gs_aligned,
        "em_spectrum": em_aligned,
        "gs_scale": gs_scale,
        "gs_stoichiometry": gs_stoichiometry,
        "emissive_mask": emissive_mask,
        "gs_method": gs_method,
        "clip_negative": bool(clip_negative),
        "allow_das": bool(allow_das),
    }
    return driver_constraints, finalise_extra


def fit_global(
    data,
    t=None,
    *,
    n_components: int | None = None,
    model_type=None,
    taus=None,
    fit_t0: bool = False,
    fit_irf: bool = False,
    t0: float = 0.0,
    irf_fwhm: float | None = None,
    coherent_artifact: bool = False,
    use_weights: bool | None = None,
    detector: int = 0,
    delay_range=None,
    probe_range=None,
    t_min: float | None = None,
    probe=None,
    sigma=None,
    fixed_spectra=None,
    zero_windows=None,
    sign_mask=None,
    ground_state=None,
    em_spectrum=None,
    gs_scale="auto",
    gs_stoichiometry=None,
    emissive_mask=None,
    gs_method: str = "positivity",
    constrain_esa_positive: bool = False,
    clip_negative: bool = False,
    allow_das: bool = False,
    **driver_kwargs,
) -> GlobalFit:
    """Global analysis of a dataset: shared lifetimes, one spectrum per component.

    ``data`` is either a :class:`pymorgan.Dataset1D` or the data matrix, in
    which case the delay axis ``t`` is the second argument.

    Parameters
    ----------
    n_components : int, optional
        Number of components; defaults to ``Settings.n_components``, or to the
        length of ``taus`` when those are given.
    model_type : ModelType or str, optional
        ``"Parallel"`` (DAS) or ``"Sequential"`` (EAS). Defaults to
        ``Settings.model_type``.
    taus : sequence, optional
        Initial lifetimes. An entry of ``inf`` (or "inf", "infinity", ...) adds
        a **non-decaying component**: the constant offset for signal that
        outlives the delay window. It is held fixed, since an optimiser cannot
        vary infinity.
    coherent_artifact : bool, default False
        Add the IRF and its first two derivatives to the design matrix, so
        cross-phase modulation and other time-zero artefacts are absorbed by
        their own amplitudes instead of distorting the shortest lifetime.
        Needs a Gaussian IRF width.
    use_weights : bool, optional
        Weight by the per-point noise. Defaults to ``Settings.use_noise_weights``.
        Requesting weights for data with no noise raises rather than quietly
        producing an SSR labelled as a chi-squared.

    Returns
    -------
    GlobalFit
    """
    from ..helpers import parse_lifetime
    from ..models import make_model
    from ..settings import get_settings

    s = get_settings()
    model_type = s.model_type if model_type is None else model_type
    if use_weights is None:
        use_weights = bool(s.use_noise_weights)

    if taus is not None:
        taus = [parse_lifetime(v, field=f"tau{i + 1}") for i, v in enumerate(taus)]
        n_components = len(taus)
    n_components = int(s.n_components if n_components is None else n_components)

    log_run_header(
        f"Global fit: {model_type}, {n_components} component(s)"
        + (" + coherent artefact" if coherent_artifact else ""),
        logger=logger,
    )
    problem = _as_problem(
        data,
        t,
        probe=probe,
        detector=detector,
        delay_range=delay_range,
        probe_range=probe_range,
        t_min=t_min,
        need_noise=bool(use_weights),
        sigma=sigma,
    )
    model = make_model(
        model_type,
        n_components,
        fit_t0=fit_t0,
        fit_irf=fit_irf,
        t0=t0,
        irf_fwhm=irf_fwhm,
        coherent_artifact=bool(coherent_artifact),
    )
    p0 = None if taus is None else model.pack(taus, t0, irf_fwhm)
    driver_constraints, finalise_extra = _prepare_gsb_and_constraints(
        model,
        data,
        problem,
        fixed_spectra=fixed_spectra,
        zero_windows=zero_windows,
        sign_mask=sign_mask,
        ground_state=ground_state,
        em_spectrum=em_spectrum,
        gs_scale=gs_scale,
        gs_stoichiometry=gs_stoichiometry,
        emissive_mask=emissive_mask,
        gs_method=gs_method,
        constrain_esa_positive=constrain_esa_positive,
        clip_negative=clip_negative,
        allow_das=allow_das,
    )

    outcome = run_fit(
        model,
        problem.t,
        problem.D,
        sigma=problem.sigma,
        use_weights=bool(use_weights),
        noise_source=problem.noise_source,
        p0=p0,
        **driver_constraints,
        **driver_kwargs,
    )
    cite("vanstokkum2004")
    return _finalise(model, outcome, problem, result_class=GlobalFit, sort=True, extra=finalise_extra)


def preview_global(
    data,
    t=None,
    *,
    taus,
    model_type=None,
    scheme=None,
    t0: float = 0.0,
    irf_fwhm: float | None = None,
    coherent_artifact: bool = False,
    use_weights: bool | None = None,
    detector: int = 0,
    delay_range=None,
    probe_range=None,
    t_min: float | None = None,
    probe=None,
    sigma=None,
    fixed_spectra=None,
    zero_windows=None,
    sign_mask=None,
    ground_state=None,
    gs_scale="auto",
    gs_stoichiometry=None,
) -> GlobalFit:
    """Evaluate a model at the given lifetimes **without** optimising.

    The spectra still follow from the data (they are the least-squares solution
    for the given ``C``), so a preview shows what those lifetimes actually imply
    and what the residual would be. Nothing is fitted, so there is no
    convergence report and no uncertainties -- and the result says so rather
    than presenting a guess as an answer.
    """
    from ..helpers import parse_lifetime
    from ..models import make_model
    from ..settings import get_settings
    from .cost import build_weights, fit_statistic

    s = get_settings()
    if use_weights is None:
        use_weights = bool(s.use_noise_weights)
    taus = [parse_lifetime(v, field=f"tau{i + 1}") for i, v in enumerate(taus)]
    log_run_header("Preview (no optimisation)", logger=logger)

    problem = _as_problem(
        data,
        t,
        probe=probe,
        detector=detector,
        delay_range=delay_range,
        probe_range=probe_range,
        t_min=t_min,
        need_noise=bool(use_weights),
        sigma=sigma,
    )
    artefact = dict(coherent_artifact=bool(coherent_artifact))
    model = (
        make_model("Target", 0, scheme=scheme, t0=t0, irf_fwhm=irf_fwhm, **artefact)
        if scheme is not None
        else make_model(
            s.model_type if model_type is None else model_type,
            len(taus),
            t0=t0,
            irf_fwhm=irf_fwhm,
            **artefact,
        )
    )
    weights = build_weights(
        problem.D, problem.sigma, use_weights=bool(use_weights), source=problem.noise_source
    )
    C = model.concentrations(problem.t, taus=taus, t0=t0, irf_fwhm=irf_fwhm)
    gs_aligned = _align_spectrum_to_problem(ground_state, data, problem)
    from .spectral_constraints import (
        build_fixed_spectra_info,
        resolve_spectral_constraints,
        solve_amplitudes_general,
    )

    constraints = resolve_spectral_constraints(
        species_labels=model.species_labels(),
        target_probe=problem.probe,
        fixed_spectra=fixed_spectra,
        zero_windows=zero_windows,
        sign_mask=sign_mask,
        raw_dataset=data,
        gs_spectrum=gs_aligned,
        n_pixels=problem.D.shape[1],
    )
    if constraints.has_constraints:
        ref_vecs, gs_warped = constraints.evaluate_references()
        gs_eff = gs_warped if gs_warped is not None else gs_aligned
        solve_res = solve_amplitudes_general(
            C,
            problem.D,
            weights.w,
            constraints=constraints,
            ref_vectors=ref_vecs,
            gs_spectrum=gs_eff,
            gs_scale=gs_scale,
            gs_stoichiometry=gs_stoichiometry,
            n_kinetic=int(model.n_components),
        )
        S, R = solve_res.S, solve_res.R
        n_amps = int(solve_res.n_amplitudes)
        fs_info = build_fixed_spectra_info(constraints, solve_res)
        zw_info = {int(k): list(v) for k, v in constraints.zero_windows.items()} if constraints.zero_windows else None
        sm_info = None if constraints.sign_mask is None else constraints.sign_mask.copy()
        ref_raw_info = (
            {int(k): (pref.x_raw.copy(), pref.y_raw.copy()) for k, pref in constraints.references.items()}
            if constraints.references
            else None
        )
    else:
        S, R = varpro.project(C, problem.D, weights.w)
        n_amps = int(S.size)
        fs_info = None
        zw_info = None
        sm_info = None
        ref_raw_info = None
    stat = fit_statistic(R, weights, n_nonlinear=0, n_amplitudes=n_amps)

    result = GlobalFit(
        taus=np.asarray(taus, dtype=float),
        tau_err=np.full(len(taus), np.nan),
        is_fixed=np.ones(len(taus), dtype=bool),
        S=S,
        R=R,
        C=C,
        model_type=str(model.model_type),
        t=problem.t,
        probe=problem.probe,
        t0=float(t0),
        irf_fwhm=irf_fwhm,
        fixed_spectra_info=fs_info,
        zero_windows=zw_info,
        sign_mask=sm_info,
        reference_spectra=ref_raw_info,
        statistic=stat,
        report=None,
        weights=weights,
        param_names=model.param_names(),
        n_components=int(model.n_components),
        n_artifact=int(model.n_artifact),
        delay_range=problem.delay_range,
        probe_range=problem.probe_range,
        t_min=problem.t_min,
        detector=problem.detector,
        source=problem.source,
        settings={
            "noise_source": problem.noise_source,
            "time_unit": problem.time_unit,
            "probe_unit": problem.probe_unit,
            "probe_label": problem.probe_label,
            "signal_unit": problem.signal_unit,
            "data_type": problem.meta.get("data_type"),
            "preview": True,
        },
    )
    logger.info("Preview (no optimisation): %s", stat)
    return result


def fit_target(
    data,
    t=None,
    *,
    scheme,
    taus=None,
    fit_t0: bool = False,
    fit_irf: bool = False,
    t0: float = 0.0,
    irf_fwhm: float | None = None,
    coherent_artifact: bool = False,
    use_weights: bool | None = None,
    detector: int = 0,
    delay_range=None,
    probe_range=None,
    t_min: float | None = None,
    probe=None,
    sigma=None,
    fixed_spectra=None,
    zero_windows=None,
    sign_mask=None,
    ground_state=None,
    em_spectrum=None,
    gs_scale="auto",
    gs_stoichiometry=None,
    emissive_mask=None,
    gs_method: str = "positivity",
    constrain_esa_positive: bool = False,
    clip_negative: bool = False,
    **driver_kwargs,
) -> TargetFit:
    """Target analysis over a compartmental scheme; the spectra are SAS.

    ``scheme`` is a key from :data:`pyrate.models.TARGET_SCHEMES` or a
    :class:`~pyrate_ta.models.TargetScheme`.

    The components are **not** reordered: a scheme defines which compartment is
    which. Note also that the rates of a branched scheme are generally not
    identifiable from a single dataset -- the fit can be perfect while the
    individual rates are not determined; the eigenvalues, which are, are stored
    on the result.
    """
    from ..helpers import parse_lifetime
    from ..models import get_scheme, make_model
    from ..models.propagator import eigen_decomposition
    from ..settings import get_settings

    s = get_settings()
    if use_weights is None:
        use_weights = bool(s.use_noise_weights)
    scheme_obj = get_scheme(scheme) if isinstance(scheme, str) else scheme
    log_run_header(
        f"Target fit: {getattr(scheme_obj, 'label', 'scheme')}"
        + (" + coherent artefact" if coherent_artifact else ""),
        logger=logger,
    )

    if taus is not None:
        taus = [parse_lifetime(v, field=f"tau{i + 1}") for i, v in enumerate(taus)]

    problem = _as_problem(
        data,
        t,
        probe=probe,
        detector=detector,
        delay_range=delay_range,
        probe_range=probe_range,
        t_min=t_min,
        need_noise=bool(use_weights),
        sigma=sigma,
    )
    model = make_model(
        "Target",
        scheme_obj.n_species,
        scheme=scheme_obj,
        fit_t0=fit_t0,
        fit_irf=fit_irf,
        t0=t0,
        irf_fwhm=irf_fwhm,
        coherent_artifact=bool(coherent_artifact),
    )
    p0 = None if taus is None else model.pack(taus, t0, irf_fwhm)
    driver_constraints, finalise_extra = _prepare_gsb_and_constraints(
        model,
        data,
        problem,
        fixed_spectra=fixed_spectra,
        zero_windows=zero_windows,
        sign_mask=sign_mask,
        ground_state=ground_state,
        em_spectrum=em_spectrum,
        gs_scale=gs_scale,
        gs_stoichiometry=gs_stoichiometry,
        emissive_mask=emissive_mask,
        gs_method=gs_method,
        constrain_esa_positive=constrain_esa_positive,
        clip_negative=clip_negative,
        allow_das=False,
    )

    outcome = run_fit(
        model,
        problem.t,
        problem.D,
        sigma=problem.sigma,
        use_weights=bool(use_weights),
        noise_source=problem.noise_source,
        p0=p0,
        **driver_constraints,
        **driver_kwargs,
    )
    cite("vanstokkum2004")

    fitted_taus, _, _ = model.unpack(outcome.params[: model.n_params])
    K = model.rate_matrix(fitted_taus)
    lam = np.sort(np.real(eigen_decomposition(K)[0]))
    finalise_extra.update(
        {
            "scheme_key": scheme_obj.key,
            "scheme_label": scheme_obj.label,
            "scheme_text": scheme_obj.source_text or None,
            "K": K,
            "eigenvalues": lam,
        }
    )
    return _finalise(
        model,
        outcome,
        problem,
        result_class=TargetFit,
        sort=False,
        extra=finalise_extra,
    )


def fit_kinetics(
    t,
    y,
    *,
    n_components: int | None = None,
    model_type=None,
    taus=None,
    fit_t0: bool = False,
    fit_irf: bool = False,
    t0: float = 0.0,
    irf_fwhm: float | None = None,
    sigma=None,
    use_weights: bool = False,
    **driver_kwargs,
) -> KineticFit:
    """Multi-exponential fit of one trace (or a few), by the same machinery.

    A single trace is the ``Np = 1`` case of a global fit: the amplitudes are
    still solved in closed form, so only the lifetimes reach the optimiser.

    Parameters
    ----------
    t : array_like ``(Nd,)``
    y : array_like ``(Nd,)`` or ``(Nd, Ncuts)``
        One trace, or several sharing the same lifetimes.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float)
        if sigma.ndim == 1:
            sigma = sigma[:, None]

    from ..helpers import parse_lifetime
    from ..models import make_model
    from ..settings import get_settings

    s = get_settings()
    model_type = s.model_type if model_type is None else model_type
    if taus is not None:
        taus = [parse_lifetime(v, field=f"tau{i + 1}") for i, v in enumerate(taus)]
        n_components = len(taus)
    n_components = int(s.n_components if n_components is None else n_components)

    problem = _as_problem(y, t, sigma=sigma)
    model = make_model(
        model_type, n_components, fit_t0=fit_t0, fit_irf=fit_irf, t0=t0, irf_fwhm=irf_fwhm
    )
    p0 = None if taus is None else model.pack(taus, t0, irf_fwhm)
    outcome = run_fit(
        model,
        problem.t,
        problem.D,
        sigma=problem.sigma,
        use_weights=bool(use_weights),
        p0=p0,
        **driver_kwargs,
    )
    return _finalise(model, outcome, problem, result_class=KineticFit, sort=True)
