"""Ground-state bleach (GSB) and stimulated emission (SE) recovery.

Transient absorption data are difference spectra::

    Delta A(lambda, t) = sum_i c_i(t) * [eps_i(lambda) - f_i * alpha * A_GS(lambda) - beta_i * sigma_SE(lambda)]

where:

- ``eps_i(lambda) >= 0`` is the pure excited-state absorption (ESA) of species ``i``.
- ``A_GS(lambda) >= 0`` is the steady-state ground-state absorption spectrum (GSB).
- ``sigma_SE(lambda) >= 0`` is the stimulated-emission cross-section spectrum
  (proportional to ``lambda^4 * F(lambda)`` in wavelength units or
  ``nu_tilde^(-2) * F(nu_tilde)`` in wavenumber/energy units).
- ``alpha >= 0`` is a **single shared** excitation-fraction scale factor across
  species (mass conservation), modulated per species only by known
  stoichiometric weights ``f_i`` (default ``1.0``).
- ``beta_i >= 0`` are **species-specific** stimulated-emission amplitudes.

Note that GSB/SE recovery applies to species-associated or evolution-associated
spectra (**EAS / SAS**), not decay-associated spectra (**DAS**), where ground-state
bleach cancels between exponential components in sequential/branched schemes.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linprog, lsq_linear

from ..log import get_logger

logger = get_logger(__name__)

_WAVELENGTH_UNIT_TOKENS = ("nm", "um", "µm", "wavelength", "angstrom")
_INV_ENERGY_UNIT_TOKENS = ("cm", "ev", "thz", "hz", "wavenumber", "energy", "frequency")


def _normalise_unit_token(probe_unit: str | None) -> str:
    if not probe_unit:
        return ""
    return (
        str(probe_unit)
        .strip()
        .lower()
        .replace("{", "")
        .replace("}", "")
        .replace("^", "")
        .replace("\\", "")
        .replace(" ", "")
    )


def to_stimulated_emission_basis(
    em_spectrum: np.ndarray,
    probe: np.ndarray | None = None,
    probe_unit: str | None = None,
) -> tuple[np.ndarray, bool]:
    """Convert spontaneous emission intensity ``F`` to stimulated-emission shape.

    Applies the Einstein-coefficient conversion factor:

    - Wavelength axis (e.g. ``nm``, ``um``): ``sigma_SE(lambda) ~ lambda^4 * F(lambda)``.
    - Wavenumber / energy / frequency axis (e.g. ``cm^-1``, ``eV``, ``THz``):
      ``sigma_SE(nu) ~ nu^(-2) * F(nu)``.

    Peak intensity is preserved so ``em_scale`` remains numerically well-scaled.
    When ``probe`` or ``probe_unit`` is unavailable or unrecognised, the input
    spectrum is returned unchanged with ``applied=False``.
    """
    em = np.maximum(0.0, np.asarray(em_spectrum, dtype=float).ravel())
    if probe is None:
        return em.copy(), False

    p = np.asarray(probe, dtype=float).ravel()
    if p.shape != em.shape:
        raise ValueError(
            f"probe length ({p.size}) does not match emission spectrum length ({em.size})"
        )

    tok = _normalise_unit_token(probe_unit)
    if not tok:
        return em.copy(), False

    if any(k in tok for k in _WAVELENGTH_UNIT_TOKENS):
        if np.any(p <= 0):
            return em.copy(), False
        se = em * (p**4)
    elif any(k in tok for k in _INV_ENERGY_UNIT_TOKENS):
        if np.any(p <= 0):
            return em.copy(), False
        se = em / (p**2)
    else:
        return em.copy(), False

    peak_in = float(np.nanmax(np.abs(em)))
    peak_out = float(np.nanmax(np.abs(se)))
    if peak_in > 0 and peak_out > 0:
        se = se * (peak_in / peak_out)
    return se, True


def _shift_spectrum(
    spectrum: np.ndarray,
    probe: np.ndarray | None,
    shift: float,
) -> np.ndarray:
    """Shift a spectrum along ``probe`` by ``shift`` (``x -> x - shift``)."""
    arr = np.asarray(spectrum, dtype=float).ravel()
    if probe is None or shift == 0.0:
        return arr
    p = np.asarray(probe, dtype=float).ravel()
    if p.shape != arr.shape:
        raise ValueError(f"probe length ({p.size}) does not match spectrum length ({arr.size})")
    order = np.argsort(p)
    p_sorted = p[order]
    s_sorted = arr[order]
    return np.maximum(0.0, np.interp(p - float(shift), p_sorted, s_sorted, left=0.0, right=0.0))


def _resolve_stoichiometry(f: np.ndarray | float | None, nc: int) -> np.ndarray:
    if f is None:
        return np.ones(nc, dtype=float)
    if np.ndim(f) == 0:
        vec = np.full(nc, float(f), dtype=float)
    else:
        vec = np.asarray(f, dtype=float).ravel()
        if vec.size != nc:
            raise ValueError(f"stoichiometry f has {vec.size} entries, expected {nc}")
    if np.any(vec < 0) or not np.all(np.isfinite(vec)):
        raise ValueError("stoichiometry f must be finite and non-negative")
    return vec


def _resolve_emissive_mask(emissive_mask: Sequence[bool] | np.ndarray | None, nc: int) -> np.ndarray:
    if emissive_mask is None:
        return np.ones(nc, dtype=bool)
    mask = np.asarray(emissive_mask, dtype=bool).ravel()
    if mask.size != nc:
        raise ValueError(f"emissive_mask has {mask.size} entries, expected {nc}")
    return mask


class BleachRecoveryResult:
    """Container for ground-state bleach & stimulated emission recovery results.

    Supports attribute access (``.S_abs``, ``.gs_scale``, ``.em_scale``,
    ``.bleach_spectra``, ``.gs_contrib``, ``.se_contrib``, ``.a_min``,
    ``.a_max``) as well as 3-item unpacking:
    ``S_abs, a, a_min = compute_absolute_spectra(...)`` or
    ``S_abs, gs_scale, em_scale = compute_absolute_spectra(...)``.
    """

    def __init__(
        self,
        S_abs: np.ndarray,
        gs_scale: np.ndarray | float,
        em_scale: np.ndarray | float | None,
        bleach_spectra: np.ndarray | None = None,
        a_min: float | None = None,
        *,
        gs_contrib: np.ndarray | None = None,
        se_contrib: np.ndarray | None = None,
        f: np.ndarray | None = None,
        emissive_mask: np.ndarray | None = None,
        has_gs: bool = True,
        has_em: bool | None = None,
        se_corrected: bool = False,
        shared_gs: bool = True,
        method: str = "positivity",
        clip_negative: bool = False,
    ):
        self.S_abs = np.asarray(S_abs, dtype=float)
        self.gs_scale = gs_scale
        self.em_scale = em_scale
        self.bleach_spectra = bleach_spectra
        self.gs_contrib = gs_contrib
        self.se_contrib = se_contrib
        self.f = f
        self.emissive_mask = emissive_mask
        self.has_gs = bool(has_gs)
        self.has_em = (em_scale is not None) if has_em is None else bool(has_em)
        self.se_corrected = bool(se_corrected)
        self.shared_gs = bool(shared_gs)
        self.method = str(method)
        self.clip_negative = bool(clip_negative)
        self.a_min = (
            float(a_min)
            if a_min is not None
            else (float(np.max(gs_scale)) if np.ndim(gs_scale) > 0 else float(gs_scale))
        )

    @property
    def a_max(self) -> float:
        """Backward-compatible alias for the positivity lower bound ``a_min``."""
        return self.a_min

    def __iter__(self):
        third = self.em_scale if self.has_em else self.a_min
        yield self.S_abs
        yield self.gs_scale
        yield third

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index):
        items = (self.S_abs, self.gs_scale, self.em_scale, self.bleach_spectra)
        return items[index]

    def __repr__(self) -> str:
        return (
            f"BleachRecoveryResult(S_abs.shape={self.S_abs.shape}, "
            f"gs_scale={self.gs_scale}, em_scale={self.em_scale}, "
            f"method={self.method!r})"
        )


def compute_min_gs_scale(
    S_diff: np.ndarray,
    gs_spectrum: np.ndarray,
    f: np.ndarray | float | None = None,
    *,
    support_threshold: float = 0.05,
    quantile: float = 1.0,
) -> float:
    """Calculate the minimum physical ground-state scale ``a_min >= 0`` for positivity.

    Finds the smallest non-negative scale factor ``alpha`` such that
    ``S_diff[:, i] + alpha * f[i] * gs_spectrum >= 0`` across pixels inside
    the active absorption band (``gs_spectrum >= support_threshold * max(gs_spectrum)``).
    Restricting to the active support prevents weak-tail division noise from
    inflating ``a_min``. Returns ``0.0`` if no negative bleach dip exists.
    """
    S_mat = np.asarray(S_diff, dtype=float)
    if S_mat.ndim == 1:
        S_mat = S_mat[:, None]
    gs = np.asarray(gs_spectrum, dtype=float).ravel()
    Np, Nc = S_mat.shape
    if gs.size != Np:
        raise ValueError(f"gs_spectrum length ({gs.size}) does not match S_diff rows ({Np})")

    gs_max = float(np.nanmax(gs)) if gs.size else 0.0
    if gs_max <= 0.0:
        return 0.0

    f_vec = _resolve_stoichiometry(f, Nc)
    thresh = max(float(support_threshold), 0.0) * gs_max
    mask = gs >= max(thresh, 1e-12)
    if not np.any(mask):
        return 0.0

    a_min = 0.0
    for i in range(Nc):
        if f_vec[i] <= 0.0:
            continue
        effective_gs = f_vec[i] * gs[mask]
        s_masked = S_mat[mask, i]
        neg = s_masked < 0.0
        if not np.any(neg):
            continue
        ratios = -s_masked[neg] / effective_gs[neg]
        val = float(np.max(ratios)) if quantile >= 1.0 else float(np.quantile(ratios, quantile))
        a_min = max(a_min, val)

    return float(a_min)


def compute_max_gs_scale(
    S_diff: np.ndarray,
    gs_spectrum: np.ndarray,
    f: np.ndarray | float | None = None,
    *,
    support_threshold: float = 0.05,
    quantile: float = 1.0,
) -> float:
    """Backward-compatible alias for :func:`compute_min_gs_scale`.

    Note that the value computed is the positivity **lower bound** ``a_min``
    needed to cancel negative GSB dips on the active absorption support.
    """
    return compute_min_gs_scale(
        S_diff,
        gs_spectrum,
        f=f,
        support_threshold=support_threshold,
        quantile=quantile,
    )


def _solve_positivity_lp(
    s_eff: np.ndarray,
    gs_cols: np.ndarray | None,
    se_cols: np.ndarray | None,
    f_vec: np.ndarray,
    em_mask: np.ndarray,
    *,
    shared_gs: bool,
    auto_gs: bool,
    auto_em: bool,
    support_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve jointly for minimal non-negative GSB and SE scale factors via LP."""
    Np, Nc = s_eff.shape
    alpha_out = np.zeros(Nc, dtype=float)
    beta_out = np.zeros(Nc, dtype=float)

    # Map free optimisation variables: [alpha_vars..., beta_vars...]
    var_names: list[tuple[str, int]] = []
    alpha_var_for: dict[int, int] = {}
    beta_var_for: dict[int, int] = {}

    if auto_gs and gs_cols is not None:
        if shared_gs:
            if np.any(f_vec > 0):
                idx = len(var_names)
                var_names.append(("gs_shared", -1))
                for i in range(Nc):
                    if f_vec[i] > 0:
                        alpha_var_for[i] = idx
        else:
            for i in range(Nc):
                if f_vec[i] > 0:
                    idx = len(var_names)
                    var_names.append(("gs", i))
                    alpha_var_for[i] = idx

    if auto_em and se_cols is not None:
        for i in range(Nc):
            if em_mask[i] and float(np.max(se_cols[:, i])) > 0:
                idx = len(var_names)
                var_names.append(("em", i))
                beta_var_for[i] = idx

    n_vars = len(var_names)
    if n_vars == 0:
        return alpha_out, beta_out

    # Objective: minimise total added spectral area (plus tiny floor for degeneracy safety)
    c_obj = np.zeros(n_vars, dtype=float)
    for idx, (kind, comp) in enumerate(var_names):
        if kind == "gs_shared":
            area = sum(float(f_vec[i] * np.sum(gs_cols[:, i])) for i in range(Nc) if f_vec[i] > 0)
            c_obj[idx] = max(area, 1e-12)
        elif kind == "gs":
            c_obj[idx] = max(float(f_vec[comp] * np.sum(gs_cols[:, comp])), 1e-12)
        elif kind == "em":
            c_obj[idx] = max(float(np.sum(se_cols[:, comp])), 1e-12)

    # Inequality constraints A_ub @ x <= b_ub over active support pixels with s_eff < 0
    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []

    for i in range(Nc):
        active = np.zeros(Np, dtype=bool)
        if i in alpha_var_for and gs_cols is not None:
            gs_i = gs_cols[:, i]
            gs_max = float(np.max(gs_i))
            if gs_max > 0:
                active |= gs_i >= max(support_threshold * gs_max, 1e-12)
        if i in beta_var_for and se_cols is not None:
            se_i = se_cols[:, i]
            se_max = float(np.max(se_i))
            if se_max > 0:
                active |= se_i >= max(support_threshold * se_max, 1e-12)

        # Only enforce where at least one active basis covers a negative dip
        neg_idx = np.flatnonzero(active & (s_eff[:, i] < 0.0))
        for p in neg_idx:
            row = np.zeros(n_vars, dtype=float)
            has_coeff = False
            if i in alpha_var_for and gs_cols is not None:
                coeff = float(f_vec[i] * gs_cols[p, i])
                if coeff > 0:
                    row[alpha_var_for[i]] = -coeff
                    has_coeff = True
            if i in beta_var_for and se_cols is not None:
                coeff = float(se_cols[p, i])
                if coeff > 0:
                    row[beta_var_for[i]] = -coeff
                    has_coeff = True
            if has_coeff:
                rows_A.append(row)
                rows_b.append(float(s_eff[p, i]))

    if not rows_A:
        return alpha_out, beta_out

    A_ub = np.vstack(rows_A)
    b_ub = np.asarray(rows_b, dtype=float)

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, None), method="highs")
    if not res.success or res.x is None:
        logger.warning("GSB/SE positivity LP did not converge (%s); falling back to zero.", res.message)
        return alpha_out, beta_out

    x_sol = np.maximum(0.0, np.asarray(res.x, dtype=float))
    for i, var_idx in alpha_var_for.items():
        alpha_out[i] = float(x_sol[var_idx])
    for i, var_idx in beta_var_for.items():
        beta_out[i] = float(x_sol[var_idx])
    return alpha_out, beta_out


def _solve_smoothness_bounded(
    s_eff: np.ndarray,
    gs_cols: np.ndarray | None,
    se_cols: np.ndarray | None,
    f_vec: np.ndarray,
    em_mask: np.ndarray,
    alpha_lb: np.ndarray,
    beta_lb: np.ndarray,
    *,
    shared_gs: bool,
    auto_gs: bool,
    auto_em: bool,
    support_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimise 2nd-difference roughness in the GSB/SE window subject to positivity bounds."""
    Np, Nc = s_eff.shape
    if Np < 3:
        return alpha_lb, beta_lb

    var_names: list[tuple[str, int]] = []
    alpha_var_for: dict[int, int] = {}
    beta_var_for: dict[int, int] = {}
    lb_list: list[float] = []

    if auto_gs and gs_cols is not None:
        if shared_gs:
            if np.any(f_vec > 0):
                idx = len(var_names)
                var_names.append(("gs_shared", -1))
                lb_list.append(float(np.max(alpha_lb[f_vec > 0])))
                for i in range(Nc):
                    if f_vec[i] > 0:
                        alpha_var_for[i] = idx
        else:
            for i in range(Nc):
                if f_vec[i] > 0:
                    idx = len(var_names)
                    var_names.append(("gs", i))
                    lb_list.append(float(alpha_lb[i]))
                    alpha_var_for[i] = idx

    if auto_em and se_cols is not None:
        for i in range(Nc):
            if em_mask[i] and float(np.max(se_cols[:, i])) > 0:
                idx = len(var_names)
                var_names.append(("em", i))
                lb_list.append(float(beta_lb[i]))
                beta_var_for[i] = idx

    n_vars = len(var_names)
    if n_vars == 0:
        return alpha_lb, beta_lb

    # Second-difference operator D2 of shape (Np - 2, Np)
    D2 = np.zeros((Np - 2, Np), dtype=float)
    idx_r = np.arange(Np - 2)
    D2[idx_r, idx_r] = 1.0
    D2[idx_r, idx_r + 1] = -2.0
    D2[idx_r, idx_r + 2] = 1.0

    blocks_A: list[np.ndarray] = []
    blocks_b: list[np.ndarray] = []

    for i in range(Nc):
        active = np.zeros(Np, dtype=bool)
        if i in alpha_var_for and gs_cols is not None:
            gs_i = gs_cols[:, i]
            gs_max = float(np.max(gs_i))
            if gs_max > 0:
                active |= gs_i >= max(support_threshold * gs_max, 1e-12)
        if i in beta_var_for and se_cols is not None:
            se_i = se_cols[:, i]
            se_max = float(np.max(se_i))
            if se_max > 0:
                active |= se_i >= max(support_threshold * se_max, 1e-12)

        # Keep D2 rows whose 3-point stencil touches the active window
        row_mask = active[:-2] | active[1:-1] | active[2:]
        if not np.any(row_mask):
            continue
        D2_i = D2[row_mask]

        A_i = np.zeros((D2_i.shape[0], n_vars), dtype=float)
        if i in alpha_var_for and gs_cols is not None:
            A_i[:, alpha_var_for[i]] += D2_i @ (f_vec[i] * gs_cols[:, i])
        if i in beta_var_for and se_cols is not None:
            A_i[:, beta_var_for[i]] += D2_i @ se_cols[:, i]
        b_i = -(D2_i @ s_eff[:, i])
        blocks_A.append(A_i)
        blocks_b.append(b_i)

    if not blocks_A:
        return alpha_lb, beta_lb

    A_ls = np.vstack(blocks_A)
    b_ls = np.concatenate(blocks_b)
    lb = np.asarray(lb_list, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)

    res = lsq_linear(A_ls, b_ls, bounds=(lb, ub))
    x_sol = np.maximum(lb, np.asarray(res.x, dtype=float))

    alpha_out = alpha_lb.copy()
    beta_out = beta_lb.copy()
    for i, var_idx in alpha_var_for.items():
        alpha_out[i] = float(x_sol[var_idx])
    for i, var_idx in beta_var_for.items():
        beta_out[i] = float(x_sol[var_idx])
    return alpha_out, beta_out


def recover_component_bleach(
    s_diff: np.ndarray,
    basis_matrix: np.ndarray,
    *,
    clip_negative: bool = False,
    support_threshold: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover minimal non-negative basis coefficients to eliminate negative dips in one spectrum.

    Parameters
    ----------
    s_diff : numpy.ndarray of shape (Np,)
        One component difference spectrum.
    basis_matrix : numpy.ndarray of shape (Np, K)
        Reference basis spectra (e.g. ``[A_GS, sigma_SE]``).
    clip_negative : bool, default False
        Clamp any remaining negative residuals to zero.
    support_threshold : float, default 0.05
        Relative peak fraction defining the active support of each basis column.

    Returns
    -------
    (coeffs, s_recovered) : tuple
        Fitted coefficients of shape ``(K,)`` and recovered spectrum of shape ``(Np,)``.
    """
    s = np.asarray(s_diff, dtype=float).ravel()
    B = np.asarray(basis_matrix, dtype=float)
    if B.ndim == 1:
        B = B[:, None]
    Np, K = B.shape
    if s.size != Np:
        raise ValueError(f"s_diff length ({s.size}) does not match basis rows ({Np})")

    active = np.zeros(Np, dtype=bool)
    for k in range(K):
        col = np.maximum(0.0, B[:, k])
        cmax = float(np.max(col))
        if cmax > 0:
            active |= col >= max(support_threshold * cmax, 1e-12)

    neg_idx = np.flatnonzero(active & (s < 0.0))
    if not np.any(neg_idx) or not np.any(B > 0):
        out = np.maximum(0.0, s) if clip_negative else s.copy()
        return np.zeros(K, dtype=float), out

    c_obj = np.maximum(np.sum(np.maximum(0.0, B), axis=0), 1e-12)
    A_ub = -np.maximum(0.0, B[neg_idx, :])
    b_ub = s[neg_idx]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, None), method="highs")
    coeffs = np.maximum(0.0, res.x) if (res.success and res.x is not None) else np.zeros(K)
    s_rec = s + B @ coeffs
    if clip_negative:
        s_rec = np.maximum(0.0, s_rec)
    return coeffs, s_rec


def compute_absolute_spectra(
    S_diff: np.ndarray,
    gs_spectrum: np.ndarray | None = None,
    f: np.ndarray | float | None = None,
    gs_scale: float | np.ndarray | str | None = "auto",
    *,
    em_spectrum: np.ndarray | None = None,
    em_scale: float | np.ndarray | str | None = "auto",
    probe: np.ndarray | None = None,
    probe_unit: str | None = None,
    apply_se_correction: bool = True,
    shared_gs: bool = True,
    emissive_mask: Sequence[bool] | np.ndarray | None = None,
    method: str = "positivity",
    support_threshold: float = 0.05,
    clip_negative: bool = False,
    gs_shift: float = 0.0,
    em_shift: float | np.ndarray = 0.0,
    model_type: str | None = None,
    allow_das: bool = False,
) -> BleachRecoveryResult:
    """Convert difference species spectra (EAS/SAS) to absolute excited-state spectra.

    Enforces physical mass conservation across kinetic compartments via a single
    shared ground-state bleach scale factor ``alpha`` (modulated only by the
    per-compartment stoichiometry ``f``) when ``shared_gs=True``, together with
    species-specific stimulated-emission amplitudes ``beta_i``.

    Parameters
    ----------
    S_diff : array_like, shape ``(Np, Nc)`` or ``(Np,)``
        Difference species spectra (EAS or SAS).
    gs_spectrum : array_like, shape ``(Np,)``, optional
        Steady-state ground-state absorption spectrum on the same probe grid.
    f : array_like or float, optional
        Stoichiometric ground-state bleach fraction per species (default ``1.0``).
        Use ``0.0`` for a compartment that does not bleach the ground state.
    gs_scale : float, array_like, or ``"auto"``, default ``"auto"``
        Ground-state bleach scale ``alpha``. ``"auto"`` solves automatically
        according to ``method``.
    em_spectrum : array_like, shape ``(Np,)``, optional
        Steady-state emission spectrum on the same probe grid.
    em_scale : float, array_like, or ``"auto"``, default ``"auto"``
        Stimulated-emission scale ``beta`` per species.
    probe : array_like, shape ``(Np,)``, optional
        Probe coordinate axis, required for unit-aware SE conversion or shifts.
    probe_unit : str, optional
        Probe axis unit (e.g. ``"nm"``, ``"cm^{-1}"``, ``"eV"``).
    apply_se_correction : bool, default True
        Convert spontaneous emission to stimulated emission (``lambda^4`` / ``nu^-2``)
        when ``probe`` and ``probe_unit`` are provided.
    shared_gs : bool, default True
        Enforce a single shared ``alpha`` across compartments (mass conservation).
    emissive_mask : sequence of bool, optional
        Boolean mask of length ``Nc`` indicating which species may exhibit SE.
    method : {"positivity", "smoothness", "auto"}, default "positivity"
        Automatic scale selection criterion: ``"positivity"`` finds the minimal
        non-negative scales cancelling negative dips in the active band;
        ``"smoothness"`` minimises 2nd-derivative curvature inside the active band
        bounded below by positivity.
    support_threshold : float, default 0.05
        Relative peak fraction (``0.05`` = 5% of peak) defining the active GSB/SE
        window so weak spectral tails do not amplify noise.
    clip_negative : bool, default False
        If True, clamp remaining negative residuals to zero. Disabled by default
        so unmodelled features or noise remain visible.
    gs_shift : float, default 0.0
        Optional spectral shift of ``gs_spectrum`` along ``probe`` (hot ground state).
    em_shift : float or array_like, default 0.0
        Optional per-species spectral shift of ``se_spectrum`` along ``probe``
        (dynamic Stokes shift).
    model_type : str, optional
        Kinetic model family (``"Parallel"``, ``"Sequential"``, ``"Target"``).
        Parallel (DAS) fits are rejected unless ``allow_das=True``.
    allow_das : bool, default False
        Explicit override allowing recovery on Parallel/DAS spectra.

    Returns
    -------
    BleachRecoveryResult
    """
    if (
        model_type is not None
        and not allow_das
        and str(model_type).strip().lower() in ("parallel", "das")
    ):
        raise ValueError(
            "GSB/SE recovery applies to species spectra (EAS/SAS), not Parallel DAS; "
            "refit with Sequential or Target, or pass allow_das=True to override."
        )

    S_arr = np.asarray(S_diff, dtype=float)
    if S_arr.ndim == 1:
        S_arr = S_arr[:, None]
    else:
        S_arr = np.atleast_2d(S_arr)
    Np, Nc = S_arr.shape

    f_vec = _resolve_stoichiometry(f, Nc)
    em_mask = _resolve_emissive_mask(emissive_mask, Nc)

    method_norm = str(method).strip().lower()
    if method_norm == "auto":
        method_norm = "positivity"
    if method_norm not in ("positivity", "smoothness"):
        raise ValueError(f"Unknown GSB recovery method {method!r}; expected 'positivity' or 'smoothness'")

    gs_raw = None if gs_spectrum is None else np.maximum(0.0, np.asarray(gs_spectrum, dtype=float).ravel())
    em_raw = None if em_spectrum is None else np.maximum(0.0, np.asarray(em_spectrum, dtype=float).ravel())

    has_gs = gs_raw is not None and bool(np.any(gs_raw > 0))
    has_em = em_raw is not None and bool(np.any(em_raw > 0))

    if has_gs and gs_raw.size != Np:
        raise ValueError(f"gs_spectrum length ({gs_raw.size}) does not match S_diff rows ({Np})")
    if has_em and em_raw.size != Np:
        raise ValueError(f"em_spectrum length ({em_raw.size}) does not match S_diff rows ({Np})")

    if not has_gs and not has_em:
        return BleachRecoveryResult(
            S_abs=np.maximum(0.0, S_arr) if clip_negative else S_arr.copy(),
            gs_scale=0.0 if shared_gs else np.zeros(Nc, dtype=float),
            em_scale=None,
            bleach_spectra=np.zeros_like(S_arr),
            gs_contrib=np.zeros_like(S_arr),
            se_contrib=np.zeros_like(S_arr),
            a_min=0.0,
            f=f_vec,
            emissive_mask=em_mask,
            has_gs=False,
            has_em=False,
            se_corrected=False,
            shared_gs=shared_gs,
            method=method_norm,
            clip_negative=clip_negative,
        )

    # Prepare shifted GS basis columns (Np, Nc)
    gs_cols = None
    if has_gs:
        gs_shifted = _shift_spectrum(gs_raw, probe, float(gs_shift))
        gs_cols = np.repeat(gs_shifted[:, None], Nc, axis=1)

    # Prepare unit-converted and optionally per-species shifted SE basis columns (Np, Nc)
    se_cols = None
    se_corrected = False
    if has_em:
        if apply_se_correction:
            se_base, se_corrected = to_stimulated_emission_basis(em_raw, probe=probe, probe_unit=probe_unit)
        else:
            se_base = em_raw.copy()
        if np.ndim(em_shift) == 0:
            shifts = np.full(Nc, float(em_shift), dtype=float)
        else:
            shifts = np.asarray(em_shift, dtype=float).ravel()
            if shifts.size != Nc:
                raise ValueError(f"em_shift has {shifts.size} entries, expected {Nc}")
        se_cols = np.column_stack([_shift_spectrum(se_base, probe, float(shifts[i])) for i in range(Nc)])

    def _is_auto(val) -> bool:
        return val is None or (isinstance(val, str) and val.strip().lower() in ("auto", "none", ""))

    use_auto_gs = _is_auto(gs_scale)
    use_auto_em = _is_auto(em_scale)

    def _parse_manual(val, mask_vec: np.ndarray, name: str) -> np.ndarray:
        if np.ndim(val) == 0:
            v = float(val)
            if v < 0 or not np.isfinite(v):
                raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
            return np.where(mask_vec, v, 0.0)
        arr = np.asarray(val, dtype=float).ravel()
        if arr.size != Nc:
            raise ValueError(f"{name} has {arr.size} entries, expected {Nc}")
        if np.any(arr < 0) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite and non-negative")
        return np.where(mask_vec, arr, 0.0)

    # Subtract any manually specified contributions before solving for the remaining auto ones
    alpha_vec = np.zeros(Nc, dtype=float)
    beta_vec = np.zeros(Nc, dtype=float)
    s_eff = S_arr.copy()

    if has_gs and not use_auto_gs:
        alpha_vec = _parse_manual(gs_scale, f_vec > 0, "gs_scale")
        s_eff = s_eff + gs_cols * (alpha_vec * f_vec)[None, :]

    if has_em and not use_auto_em:
        beta_vec = _parse_manual(em_scale, em_mask, "em_scale")
        s_eff = s_eff + se_cols * beta_vec[None, :]

    # Solve positivity LP for any remaining auto scales
    if (has_gs and use_auto_gs) or (has_em and use_auto_em):
        alpha_lb, beta_lb = _solve_positivity_lp(
            s_eff,
            gs_cols,
            se_cols,
            f_vec,
            em_mask,
            shared_gs=shared_gs,
            auto_gs=has_gs and use_auto_gs,
            auto_em=has_em and use_auto_em,
            support_threshold=support_threshold,
        )
        if method_norm == "smoothness":
            alpha_auto, beta_auto = _solve_smoothness_bounded(
                s_eff,
                gs_cols,
                se_cols,
                f_vec,
                em_mask,
                alpha_lb,
                beta_lb,
                shared_gs=shared_gs,
                auto_gs=has_gs and use_auto_gs,
                auto_em=has_em and use_auto_em,
                support_threshold=support_threshold,
            )
        else:
            alpha_auto, beta_auto = alpha_lb, beta_lb

        if has_gs and use_auto_gs:
            alpha_vec = alpha_auto
        if has_em and use_auto_em:
            beta_vec = beta_auto
    else:
        alpha_lb = alpha_vec.copy()

    gs_contrib = gs_cols * (alpha_vec * f_vec)[None, :] if has_gs else np.zeros_like(S_arr)
    se_contrib = se_cols * beta_vec[None, :] if has_em else np.zeros_like(S_arr)
    bleach_spectra = -(gs_contrib + se_contrib)

    S_abs = S_arr + gs_contrib + se_contrib
    if clip_negative:
        S_abs = np.maximum(0.0, S_abs)

    # Positivity lower bound a_min on the active GS support (taking SE into account)
    if has_gs:
        if use_auto_gs:
            active_alpha_lb = alpha_lb[f_vec > 0]
            a_min = float(np.max(active_alpha_lb)) if active_alpha_lb.size else 0.0
        else:
            a_min = compute_min_gs_scale(
                S_arr + se_contrib,
                gs_cols[:, 0],
                f=f_vec,
                support_threshold=support_threshold,
            )
    else:
        a_min = 0.0

    if not has_gs:
        res_gs_scale: float | np.ndarray = 0.0
    elif shared_gs:
        active_a = alpha_vec[f_vec > 0]
        res_gs_scale = float(active_a[0]) if active_a.size else 0.0
    else:
        res_gs_scale = alpha_vec

    if not has_em:
        res_em_scale: float | np.ndarray | None = None
    elif Nc == 1:
        res_em_scale = float(beta_vec[0])
    else:
        res_em_scale = beta_vec

    return BleachRecoveryResult(
        S_abs=S_abs,
        gs_scale=res_gs_scale,
        em_scale=res_em_scale,
        bleach_spectra=bleach_spectra,
        a_min=a_min,
        gs_contrib=gs_contrib,
        se_contrib=se_contrib,
        f=f_vec,
        emissive_mask=em_mask,
        has_gs=has_gs,
        has_em=has_em,
        se_corrected=se_corrected,
        shared_gs=shared_gs,
        method="manual" if (not use_auto_gs and not use_auto_em) else method_norm,
        clip_negative=clip_negative,
    )


def estimate_excitation_fraction(
    *,
    pulse_energy_uJ: float,
    pump_wavelength_nm: float,
    beam_fwhm_um: float,
    absorbance_at_pump: float,
    path_length_cm: float,
    concentration_M: float | None = None,
    epsilon_pump_M_cm: float | None = None,
) -> dict[str, float]:
    """Estimate excited-state fraction ``alpha`` from pump actinometry parameters.

    Uses a Gaussian spatial beam profile with effective area
    ``A_eff = (pi / (4 * ln 2)) * FWHM^2`` and Beer-Lambert absorption
    ``f_abs = 1 - 10^(-A_pump)``.

    Returns a dictionary containing ``alpha``, ``alpha_mOD`` (``1000 * alpha``
    when ``A_GS`` is supplied as steady-state OD), ``delta_c_M``, ``c0_M``,
    ``fluence_mJ_cm2``, ``photon_fluence_cm2``, and ``f_abs``.
    """
    h = 6.62607015e-34  # J*s
    c = 299792458.0  # m/s
    n_a = 6.02214076e23  # mol^-1

    energy_j = float(pulse_energy_uJ) * 1e-6
    lam_m = float(pump_wavelength_nm) * 1e-9
    fwhm_cm = float(beam_fwhm_um) * 1e-4
    a_pump = float(absorbance_at_pump)
    path_cm = float(path_length_cm)

    if energy_j <= 0 or lam_m <= 0 or fwhm_cm <= 0 or path_cm <= 0 or a_pump <= 0:
        raise ValueError("pulse_energy_uJ, pump_wavelength_nm, beam_fwhm_um, absorbance_at_pump, and path_length_cm must be > 0")

    if concentration_M is None:
        if epsilon_pump_M_cm is None or float(epsilon_pump_M_cm) <= 0:
            raise ValueError("Provide either concentration_M > 0 or epsilon_pump_M_cm > 0")
        c0_M = a_pump / (float(epsilon_pump_M_cm) * path_cm)
    else:
        c0_M = float(concentration_M)
        if c0_M <= 0:
            raise ValueError("concentration_M must be > 0")

    area_cm2 = (np.pi / (4.0 * np.log(2.0))) * (fwhm_cm**2)
    e_photon_j = h * c / lam_m
    n_photons = energy_j / e_photon_j
    photon_fluence_cm2 = n_photons / area_cm2
    fluence_mJ_cm2 = (energy_j * 1e3) / area_cm2

    f_abs = 1.0 - 10.0 ** (-a_pump)
    # 1 L = 1000 cm^3; excited concentration in mol / L across the illuminated volume (area * path_cm)
    moles_excited = (n_photons * f_abs) / n_a
    vol_l = (area_cm2 * path_cm) * 1e-3
    delta_c_M = moles_excited / vol_l
    alpha = delta_c_M / c0_M

    return {
        "alpha": float(alpha),
        "alpha_mOD": float(1000.0 * alpha),
        "delta_c_M": float(delta_c_M),
        "c0_M": float(c0_M),
        "fluence_mJ_cm2": float(fluence_mJ_cm2),
        "photon_fluence_cm2": float(photon_fluence_cm2),
        "f_abs": float(f_abs),
    }


def to_molar_extinction(
    S_abs: np.ndarray,
    *,
    gs_scale: float | np.ndarray | None = None,
    gs_epsilon: np.ndarray | None = None,
    concentration_M: float | None = None,
    path_length_cm: float | None = None,
    signal_unit: str = "mOD",
) -> np.ndarray:
    """Convert recovered ``S_abs`` into molar extinction coefficients ``eps_i`` (M^-1 cm^-1).

    Supports two conventions:

    1. ``gs_spectrum`` passed to :func:`compute_absolute_spectra` was already in
       ``M^-1 cm^-1`` (``gs_epsilon=None``): returns ``S_abs / gs_scale``.
    2. ``gs_spectrum`` was normalised to unit peak (``max = 1``) and
       ``gs_epsilon`` supplies the steady-state molar extinction spectrum (or
       peak value) in ``M^-1 cm^-1``: returns ``S_abs * max(gs_epsilon) / gs_scale``.
    3. ``gs_scale`` is the dimensionless excitation fraction ``alpha`` (e.g. from
       :func:`estimate_excitation_fraction`) and ``concentration_M`` &
       ``path_length_cm`` are provided: divides by ``alpha * c0 * path_length``
       after converting ``mOD`` to ``OD`` (factor ``1e-3``).
    """
    S_arr = np.asarray(S_abs, dtype=float)
    unit_factor = 1e-3 if str(signal_unit).strip().lower() == "mod" else 1.0

    if concentration_M is not None and path_length_cm is not None:
        if gs_scale is None:
            raise ValueError("gs_scale (excitation fraction alpha) is required with concentration_M")
        c0 = float(concentration_M)
        ell = float(path_length_cm)
        if c0 <= 0 or ell <= 0:
            raise ValueError("concentration_M and path_length_cm must be > 0")
        alpha = np.asarray(gs_scale, dtype=float)
        return (S_arr * unit_factor) / (alpha * c0 * ell)

    if gs_scale is None:
        raise ValueError("Provide gs_scale (or concentration_M + path_length_cm)")
    alpha = np.asarray(gs_scale, dtype=float)
    if np.any(alpha <= 0):
        raise ValueError("gs_scale must be > 0 to convert to molar extinction")
    if gs_epsilon is not None:
        eps_ref = np.asarray(gs_epsilon, dtype=float).ravel()
        peak_eps = float(np.nanmax(eps_ref))
        if peak_eps <= 0:
            raise ValueError("gs_epsilon must have positive peak")
        return S_arr * (peak_eps / alpha)
    return S_arr / alpha
