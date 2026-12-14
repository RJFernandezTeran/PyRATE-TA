"""Fixed / known reference spectra, probe-axis warping, and spectral constraints.

Supports pinning any subset of kinetic components (in Parallel/Sequential Global
models) or compartments (in Target models) to user-supplied 1D reference spectra:

- **Shape-only** (``scale="free"`` or ``"non_negative"``): ``S[:, k] = gamma_k * r_k``,
  solving the scalar multiplier ``gamma_k`` linearly inside variable projection
  (**1** amplitude degree of freedom instead of ``Np``).
- **Fixed absolute amplitude** (``scale=<float>``): ``S[:, k] = scale * r_k``,
  pre-subtracted from the data (**0** amplitude degrees of freedom).
- **Probe-axis calibration shifts & non-linear warps** (``shift``, ``fit_shift``,
  ``warp_mode="constant" | "reciprocal" | "linear" | "quadratic"``): adjusts the
  probe axis of pinned references (independently or tied as a single instrument
  calibration curve across references) using smooth ``PchipInterpolator`` evaluation.
- **Per-species sign constraints & zero-absorption windows** (``sign_mask``,
  ``zero_windows``): restricts unpinned species spectra to non-negative / non-positive
  values or exact zero over known non-absorbing probe intervals.

All variable-projection solves operate in ``O(Nd * Np)`` via Schur complement
and batched per-pixel QR/SVD without ever materialising an ``(Np*Nc) x (Np*Nc)``
Kronecker matrix.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..log import get_logger

logger = get_logger(__name__)

VALID_WARP_MODES = ("constant", "reciprocal", "linear", "quadratic")


def warp_coeff_count(warp_mode: str) -> int:
    """Number of polynomial/calibration coefficients for ``warp_mode``."""
    mode = str(warp_mode).strip().lower()
    if mode not in VALID_WARP_MODES:
        raise ValueError(
            f"Unknown warp_mode {warp_mode!r}; expected one of {VALID_WARP_MODES}"
        )
    return {"constant": 1, "reciprocal": 1, "linear": 2, "quadratic": 3}[mode]


def _normalise_shift_coeffs(shift: float | Sequence[float], warp_mode: str) -> tuple[float, ...]:
    n_w = warp_coeff_count(warp_mode)
    if np.ndim(shift) == 0:
        c0 = float(shift)
        if not np.isfinite(c0):
            raise ValueError(f"shift must be finite, got {shift!r}")
        if n_w == 1:
            return (c0,)
        return (c0,) + (0.0,) * (n_w - 1)
    arr = np.asarray(shift, dtype=float).ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"shift coefficients must be finite, got {shift!r}")
    if arr.size == 1:
        return (float(arr[0]),) + (0.0,) * (n_w - 1)
    if arr.size > n_w:
        raise ValueError(
            f"shift has {arr.size} coefficients, expected at most {n_w} for warp_mode={warp_mode!r}"
        )
    padded = list(arr.tolist()) + [0.0] * (n_w - arr.size)
    return tuple(float(v) for v in padded)


def warp_probe_coordinates(
    target_probe: np.ndarray,
    warp_mode: str,
    coeffs: float | Sequence[float],
) -> np.ndarray:
    """Map dataset probe coordinates ``x`` to reference coordinates ``x_ref(x)``.

    Uses normalized Legendre polynomials on ``[-1, 1]`` for ``"linear"`` and
    ``"quadratic"`` warps so every coefficient shares the native probe unit and
    remains well-conditioned.
    """
    x = np.asarray(target_probe, dtype=float)
    c = _normalise_shift_coeffs(coeffs, warp_mode)
    mode = str(warp_mode).strip().lower()

    if mode == "constant":
        return x - c[0]

    x_min = float(np.nanmin(x))
    x_max = float(np.nanmax(x))
    x_c = 0.5 * (x_min + x_max)
    h = max(0.5 * (x_max - x_min), 1e-12)

    if mode == "reciprocal":
        if x_min <= 0.0:
            raise ValueError(
                "warp_mode='reciprocal' requires strictly positive probe coordinates "
                f"(got min={x_min:.4g})."
            )
        x_c_prime = x_c - c[0]
        if x_c_prime <= 0.0:
            raise ValueError(
                f"Reciprocal shift c0={c[0]:.4g} moves window center {x_c:.4g} to non-positive coordinate."
            )
        delta_inv = (1.0 / x_c_prime) - (1.0 / x_c)
        denom = (1.0 / x) + delta_inv
        if np.any(denom <= 0.0):
            raise ValueError(
                f"Reciprocal shift c0={c[0]:.4g} produces non-positive inverse probe coordinates."
            )
        return 1.0 / denom

    u = (x - x_c) / h
    if mode == "linear":
        return x - (c[0] + c[1] * u)

    # quadratic: Legendre basis P0=1, P1=u, P2=0.5*(3*u^2 - 1)
    p2 = 0.5 * (3.0 * u * u - 1.0)
    return x - (c[0] + c[1] * u + c[2] * p2)


def effective_shift_summary(
    target_probe: np.ndarray,
    warp_mode: str,
    coeffs: Sequence[float],
) -> dict[str, float]:
    """Return effective shift ``x - x_ref(x)`` at window ``min``, ``center``, and ``max``."""
    x = np.asarray(target_probe, dtype=float).ravel()
    x_min = float(np.nanmin(x))
    x_max = float(np.nanmax(x))
    x_c = 0.5 * (x_min + x_max)
    pts = np.array([x_min, x_c, x_max], dtype=float)
    x_ref = warp_probe_coordinates(pts, warp_mode, coeffs)
    d = pts - x_ref
    return {"min": float(d[0]), "center": float(d[1]), "max": float(d[2])}


def default_warp_bounds(
    target_probe: np.ndarray,
    warp_mode: str,
    init_coeffs: Sequence[float],
    user_bounds: Any = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute monotonic box bounds ``(lo, hi)`` for warp coefficients."""
    mode = str(warp_mode).strip().lower()
    n_w = warp_coeff_count(mode)
    c_init = _normalise_shift_coeffs(init_coeffs, mode)

    x = np.sort(np.asarray(target_probe, dtype=float).ravel())
    x_min = float(x[0]) if x.size else 0.0
    x_max = float(x[-1]) if x.size else 1.0
    span = max(x_max - x_min, 1e-12)
    h = max(0.5 * span, 1e-12)
    diffs = np.diff(x)
    diffs = diffs[diffs > 0]
    med_step = float(np.median(diffs)) if diffs.size else 0.01 * span
    d_max = min(max(5.0 * med_step, 0.025 * span), 0.15 * span)
    if not np.isfinite(d_max) or d_max <= 0.0:
        d_max = 1.0

    def _cap_reciprocal_lo_hi(lo0: float, hi0: float) -> tuple[float, float]:
        if x_min <= 0.0:
            raise ValueError(
                "warp_mode='reciprocal' requires strictly positive probe coordinates "
                f"(got min={x_min:.4g})."
            )
        x_c = 0.5 * (x_min + x_max)
        # Keep x_c - c0 >= 0.5 * x_c  =>  c0 <= 0.5 * x_c
        hi_safe = min(hi0, 0.5 * x_c)
        # Keep 1/x_max + (1/(x_c - c0) - 1/x_c) >= 0.2 / x_max
        # => 1/(x_c - c0) >= 1/x_c - 0.8/x_max
        min_inv_c = (1.0 / x_c) - (0.8 / x_max)
        if min_inv_c > 0.0:
            max_xc_prime = 1.0 / min_inv_c
            lo_safe = max(lo0, x_c - max_xc_prime)
        else:
            lo_safe = lo0
        if lo_safe >= hi_safe:
            lo_safe = min(c_init[0] - 0.1 * d_max, hi_safe - 1e-6)
        return float(lo_safe), float(hi_safe)

    if user_bounds is not None:
        if (
            isinstance(user_bounds, (tuple, list))
            and len(user_bounds) == 2
            and np.ndim(user_bounds[0]) == 0
            and np.ndim(user_bounds[1]) == 0
        ):
            lo0, hi0 = sorted((float(user_bounds[0]), float(user_bounds[1])))
            if mode == "reciprocal":
                lo0, hi0 = _cap_reciprocal_lo_hi(lo0, hi0)
            if n_w == 1:
                return (lo0,), (hi0,)
            w0 = max(0.5 * (hi0 - lo0), 1e-9)
            lo_list = [lo0]
            hi_list = [hi0]
            if n_w >= 2:
                lo_list.append(max(c_init[1] - 0.5 * w0, -0.25 * h))
                hi_list.append(min(c_init[1] + 0.5 * w0, 0.25 * h))
            if n_w >= 3:
                lo_list.append(max(c_init[2] - 0.25 * w0, -0.12 * h))
                hi_list.append(min(c_init[2] + 0.25 * w0, 0.12 * h))
            return tuple(lo_list), tuple(hi_list)

        pairs = list(user_bounds)
        if len(pairs) != n_w:
            raise ValueError(
                f"shift_bounds has {len(pairs)} pair(s), expected {n_w} for warp_mode={mode!r}"
            )
        lo_out: list[float] = []
        hi_out: list[float] = []
        for idx, pair in enumerate(pairs):
            a, b = sorted((float(pair[0]), float(pair[1])))
            if idx == 0 and mode == "reciprocal":
                a, b = _cap_reciprocal_lo_hi(a, b)
            elif idx == 1:
                a = max(a, -0.45 * h)
                b = min(b, 0.45 * h)
            elif idx == 2:
                a = max(a, -0.16 * h)
                b = min(b, 0.16 * h)
            lo_out.append(a)
            hi_out.append(b)
        return tuple(lo_out), tuple(hi_out)

    lo0, hi0 = c_init[0] - d_max, c_init[0] + d_max
    if mode == "reciprocal":
        lo0, hi0 = _cap_reciprocal_lo_hi(lo0, hi0)
    if n_w == 1:
        return (float(lo0),), (float(hi0),)

    lo_list = [float(lo0)]
    hi_list = [float(hi0)]
    if n_w >= 2:
        lo_list.append(float(max(c_init[1] - 0.5 * d_max, -0.25 * h)))
        hi_list.append(float(min(c_init[1] + 0.5 * d_max, 0.25 * h)))
    if n_w >= 3:
        lo_list.append(float(max(c_init[2] - 0.25 * d_max, -0.12 * h)))
        hi_list.append(float(min(c_init[2] + 0.25 * d_max, 0.12 * h)))
    return tuple(lo_list), tuple(hi_list)


@dataclass(frozen=True)
class ReferenceSpectrumSpec:
    """Specification for pinning a kinetic component or compartment to a known spectrum.

    Parameters
    ----------
    spectrum : str, Path, ndarray, tuple
        File path (loaded via :func:`pyrate_ta.io.reference.load_reference_spectrum`),
        ``(probe, y)`` pair, 1D ``numpy.ndarray``, or ``(fit_result, species)`` /
        ``(joint_fit, species, dataset_index)`` extracted from a prior fit.
    scale : {"free", "non_negative"} or float, default "free"
        ``"free"`` or ``"non_negative"`` solves a single scalar multiplier
        ``gamma_k`` linearly inside variable projection (1 amplitude DoF).
        A numeric float fixes the absolute amplitude (0 amplitude DoFs).
    kind : {"difference", "absorption"}, default "difference"
        ``"difference"`` enters ``D ~ C @ S_diff.T`` directly.
        ``"absorption"`` represents pure positive species absorption and
        subtracts ``alpha * f_k * gs_spectrum`` when a ground-state reference
        is supplied.
    probe : array_like, optional
        Explicit probe coordinates when ``spectrum`` is a 1D array on a
        different grid than the fitted dataset.
    shift : float or sequence of float, default 0.0
        Initial or fixed probe-axis calibration shift/warp coefficients in the
        dataset's native probe unit.
    fit_shift : bool or "shared", default False
        Whether to optimise the probe-axis shift/warp inside ``least_squares``.
        ``"shared"`` ties multiple pinned references on the same dataset to a
        single instrument calibration warp.
    warp_mode : {"constant", "reciprocal", "linear", "quadratic"}, default "constant"
        Functional form of the probe-axis shift/warp.
    shift_bounds : tuple or sequence of tuples, optional
        Optional bounds for the shift/warp coefficients.
    apply_shared_warp_to_gs : bool, default True
        When ``fit_shift="shared"`` is active, apply the same instrument warp
        to ``ground_state`` so GSB subtraction remains aligned.
    label : str, optional
        Human-readable label for reports and headers.
    source_path : str, optional
        Originating file path for script export and provenance.
    clip_non_negative : bool, optional
        Override negative clipping during interpolation. Defaults to ``False``
        for ``kind="difference"`` and ``True`` for ``kind="absorption"``.
    """

    spectrum: Any
    scale: Literal["free", "non_negative"] | float = "free"
    kind: Literal["difference", "absorption"] = "difference"
    probe: np.ndarray | None = None
    shift: float | Sequence[float] = 0.0
    fit_shift: bool | Literal["shared"] = False
    warp_mode: Literal["constant", "reciprocal", "linear", "quadratic"] = "constant"
    shift_bounds: tuple[float, float] | Sequence[tuple[float, float]] | None = None
    apply_shared_warp_to_gs: bool = True
    label: str | None = None
    source_path: str | None = None
    clip_non_negative: bool | None = None

    def __post_init__(self) -> None:
        kind_norm = str(self.kind).strip().lower()
        if kind_norm not in ("difference", "absorption"):
            raise ValueError(f"kind must be 'difference' or 'absorption', got {self.kind!r}")
        object.__setattr__(self, "kind", kind_norm)

        warp_norm = str(self.warp_mode).strip().lower()
        if warp_norm not in VALID_WARP_MODES:
            raise ValueError(f"warp_mode must be one of {VALID_WARP_MODES}, got {self.warp_mode!r}")
        object.__setattr__(self, "warp_mode", warp_norm)

        if isinstance(self.scale, str):
            sc_norm = self.scale.strip().lower()
            if sc_norm not in ("free", "non_negative"):
                raise ValueError(
                    f"scale string must be 'free' or 'non_negative', got {self.scale!r}"
                )
            object.__setattr__(self, "scale", sc_norm)
        elif isinstance(self.scale, bool):
            raise TypeError("scale must be 'free', 'non_negative', or a finite float, not bool")
        else:
            sc_val = float(self.scale)
            if not np.isfinite(sc_val):
                raise ValueError(f"fixed numeric scale must be finite, got {self.scale!r}")
            object.__setattr__(self, "scale", sc_val)

        if isinstance(self.fit_shift, str):
            fs_norm = self.fit_shift.strip().lower()
            if fs_norm != "shared":
                raise ValueError(
                    f"fit_shift string must be 'shared', got {self.fit_shift!r}"
                )
            object.__setattr__(self, "fit_shift", "shared")
        else:
            object.__setattr__(self, "fit_shift", bool(self.fit_shift))

        _normalise_shift_coeffs(self.shift, warp_norm)


def _is_fit_result_like(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes, Path, np.ndarray, list, tuple)):
        return False
    return (hasattr(obj, "taus") and hasattr(obj, "S")) or (
        hasattr(obj, "datasets") and hasattr(obj, "taus")
    )


def extract_species_spectrum(
    fit: Any,
    species: int | str,
    *,
    absolute: bool = False,
    dataset_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(probe, spectrum)`` for one component/compartment from a fit result.

    Works with live ``GlobalFit`` / ``TargetFit`` / ``JointGlobalFit`` /
    ``JointTargetFit`` objects as well as reopened ``LoadedFit`` /
    ``LoadedJointFit`` sessions.
    """
    if fit is None:
        raise ValueError("fit cannot be None")

    target_fit = fit
    if hasattr(fit, "datasets"):
        if dataset_index is not None:
            idx_ds = int(dataset_index)
            if not (0 <= idx_ds < len(fit.datasets)):
                raise IndexError(
                    f"dataset_index={idx_ds} out of range for joint fit with {len(fit.datasets)} datasets"
                )
            target_fit = fit.datasets[idx_ds]
        elif str(getattr(fit, "spectra_mode", "")) == "shared" and getattr(fit, "S", None) is not None:
            target_fit = fit
        else:
            raise ValueError(
                "Joint fit has independent spectra per dataset; pass dataset_index=0..M-1."
            )

    probe = getattr(target_fit, "probe", None)
    if probe is None:
        raise ValueError("Selected fit result does not carry a probe axis.")
    probe_arr = np.asarray(probe, dtype=float).ravel()

    n_kin = int(getattr(target_fit, "n_kinetic", 0) or 0)
    if n_kin <= 0:
        S_raw = getattr(target_fit, "S", None)
        n_kin = int(np.shape(S_raw)[1]) if S_raw is not None else 0
    labels = list(target_fit.species_labels())[:n_kin] if hasattr(target_fit, "species_labels") else [
        f"S{i + 1}" for i in range(n_kin)
    ]

    if isinstance(species, (int, np.integer)):
        sp_idx = int(species)
        if not (0 <= sp_idx < n_kin):
            raise IndexError(f"species index {sp_idx} out of range (0..{n_kin - 1})")
    elif isinstance(species, str):
        tok = species.strip()
        if tok in labels:
            sp_idx = labels.index(tok)
        else:
            lower_map = {lbl.lower(): i for i, lbl in enumerate(labels)}
            if tok.lower() in lower_map:
                sp_idx = lower_map[tok.lower()]
            else:
                raise ValueError(f"Unknown species {species!r}; available species: {labels}")
    else:
        raise TypeError(f"species must be int or str, got {type(species).__name__}")

    if absolute:
        S_mat = getattr(target_fit, "S_abs", None)
        if S_mat is None:
            raise ValueError("Absolute spectra (S_abs) are not available on this fit result.")
    else:
        S_mat = getattr(target_fit, "S", None)
        if S_mat is None:
            raise ValueError("Species spectra matrix S is not available on this fit result.")

    S_arr = np.atleast_2d(np.asarray(S_mat, dtype=float))
    if S_arr.shape[0] != probe_arr.size:
        raise ValueError(
            f"Spectra rows ({S_arr.shape[0]}) do not match probe length ({probe_arr.size})."
        )
    return probe_arr.copy(), S_arr[:, sp_idx].copy()


def _resolve_species_key(key: int | str, species_labels: Sequence[str]) -> int:
    n_kin = len(species_labels)
    if isinstance(key, (int, np.integer)):
        idx = int(key)
        if not (0 <= idx < n_kin):
            raise ValueError(f"Species index {idx} out of range for {n_kin} species ({list(species_labels)})")
        return idx
    if isinstance(key, str):
        tok = key.strip()
        if tok in species_labels:
            return list(species_labels).index(tok)
        lower_map = {lbl.lower(): i for i, lbl in enumerate(species_labels)}
        if tok.lower() in lower_map:
            return lower_map[tok.lower()]
        raise ValueError(f"Unknown species {key!r}; available species: {list(species_labels)}")
    raise TypeError(f"Species key must be int or str, got {type(key).__name__}")


def _resolve_raw_reference(
    spec: ReferenceSpectrumSpec,
    target_probe: np.ndarray,
    raw_dataset: Any = None,
) -> tuple[np.ndarray, np.ndarray, str | None, str | None]:
    """Return ``(x_raw_sorted, y_raw_sorted, label, source_path)``."""
    from ..io.reference import load_reference_spectrum, sort_and_dedup_reference

    src = spec.spectrum
    label = spec.label
    source_path = spec.source_path

    if isinstance(src, (str, Path)):
        p = Path(src)
        x_raw, y_raw = load_reference_spectrum(p)
        source_path = source_path or str(p)
        label = label or p.stem
        return x_raw, y_raw, label, source_path

    if isinstance(src, tuple):
        if len(src) in (2, 3) and _is_fit_result_like(src[0]):
            fit_obj = src[0]
            sp_key = src[1]
            ds_idx = src[2] if len(src) == 3 else None
            x_ext, y_ext = extract_species_spectrum(fit_obj, sp_key, dataset_index=ds_idx)
            x_raw, y_raw = sort_and_dedup_reference(x_ext, y_ext)
            label = label or f"{sp_key}"
            return x_raw, y_raw, label, source_path
        if len(src) == 2:
            x_raw, y_raw = sort_and_dedup_reference(src[0], src[1])
            return x_raw, y_raw, label, source_path
        raise ValueError(f"Unsupported tuple reference input of length {len(src)}")

    arr = np.asarray(src, dtype=float).ravel()
    if spec.probe is not None:
        x_raw, y_raw = sort_and_dedup_reference(spec.probe, arr)
        return x_raw, y_raw, label, source_path

    tp = np.asarray(target_probe, dtype=float).ravel()
    if arr.size == tp.size:
        x_raw, y_raw = sort_and_dedup_reference(tp, arr)
        return x_raw, y_raw, label, source_path

    if raw_dataset is not None and getattr(raw_dataset, "probe", None) is not None:
        full_p = np.asarray(raw_dataset.probe, dtype=float).ravel()
        if full_p.size == arr.size:
            x_raw, y_raw = sort_and_dedup_reference(full_p, arr)
            return x_raw, y_raw, label, source_path

    raise ValueError(
        f"Reference spectrum length ({arr.size}) does not match target probe length ({tp.size}); "
        "pass (probe, y) or ReferenceSpectrumSpec(..., probe=...) for an explicit grid."
    )


@dataclass
class _PreparedReference:
    """Compiled reference evaluator with cached ``PchipInterpolator``."""

    species_index: int
    species_label: str
    spec: ReferenceSpectrumSpec
    x_raw: np.ndarray
    y_raw: np.ndarray
    target_probe: np.ndarray
    scale_mode: Literal["free", "non_negative", "fixed"]
    fixed_scale: float | None
    kind: Literal["difference", "absorption"]
    warp_mode: str
    init_coeffs: tuple[float, ...]
    fit_shift: bool | Literal["shared"]
    bounds_lo: tuple[float, ...]
    bounds_hi: tuple[float, ...]
    clip_non_negative: bool
    apply_shared_warp_to_gs: bool
    label: str | None
    source_path: str | None
    _interp: Any = field(repr=False)
    r_init: np.ndarray = field(repr=False)

    def evaluate(self, coeffs: Sequence[float] | None = None) -> np.ndarray:
        c = self.init_coeffs if coeffs is None else coeffs
        x_ref = warp_probe_coordinates(self.target_probe, self.warp_mode, c)
        val = np.asarray(self._interp(x_ref), dtype=float)
        val = np.where(np.isfinite(val), val, 0.0)
        if self.clip_non_negative:
            val = np.maximum(0.0, val)
        return val


def _prepare_reference(
    species_index: int,
    species_label: str,
    raw_spec: Any,
    target_probe: np.ndarray,
    raw_dataset: Any = None,
) -> _PreparedReference:
    from scipy.interpolate import PchipInterpolator

    spec = (
        raw_spec
        if isinstance(raw_spec, ReferenceSpectrumSpec)
        else ReferenceSpectrumSpec(spectrum=raw_spec)
    )
    x_raw, y_raw, label, source_path = _resolve_raw_reference(spec, target_probe, raw_dataset)
    eff_clip = (spec.kind == "absorption") if spec.clip_non_negative is None else bool(spec.clip_non_negative)
    interp = PchipInterpolator(x_raw, y_raw, extrapolate=False)

    init_coeffs = _normalise_shift_coeffs(spec.shift, spec.warp_mode)
    tp = np.asarray(target_probe, dtype=float).ravel()

    # Check initial overlap and non-zero norm
    x_ref_0 = warp_probe_coordinates(tp, spec.warp_mode, init_coeffs)
    r_min, r_max = float(x_raw[0]), float(x_raw[-1])
    q_min, q_max = float(np.nanmin(x_ref_0)), float(np.nanmax(x_ref_0))
    if r_max < q_min or r_min > q_max:
        raise ValueError(
            f"Reference spectrum for species {species_label!r} [{r_min:.4g}, {r_max:.4g}] "
            f"does not overlap fitted probe window [{q_min:.4g}, {q_max:.4g}]."
        )

    r_init = np.asarray(interp(x_ref_0), dtype=float)
    r_init = np.where(np.isfinite(r_init), r_init, 0.0)
    if eff_clip:
        r_init = np.maximum(0.0, r_init)
    if float(np.linalg.norm(r_init)) <= 1e-15:
        raise ValueError(
            f"Reference spectrum for species {species_label!r} has zero norm on the fitted probe grid."
        )

    if isinstance(spec.scale, str):
        scale_mode: Literal["free", "non_negative", "fixed"] = spec.scale  # type: ignore[assignment]
        fixed_scale = None
        fit_shift = spec.fit_shift
    else:
        scale_mode = "fixed"
        fixed_scale = float(spec.scale)
        fit_shift = spec.fit_shift
        if abs(fixed_scale) == 0.0 and fit_shift:
            logger.warning(
                "Species %s has fixed scale=0.0; disabling fit_shift for this reference.",
                species_label,
            )
            fit_shift = False

    lo_b, hi_b = default_warp_bounds(tp, spec.warp_mode, init_coeffs, spec.shift_bounds)
    # Clip initial guess inside bounds if user supplied bounds around zero etc.
    init_clipped = tuple(
        float(np.clip(c0, lo_i, hi_i))
        for c0, lo_i, hi_i in zip(init_coeffs, lo_b, hi_b, strict=True)
    )

    return _PreparedReference(
        species_index=species_index,
        species_label=species_label,
        spec=spec,
        x_raw=x_raw,
        y_raw=y_raw,
        target_probe=tp.copy(),
        scale_mode=scale_mode,
        fixed_scale=fixed_scale,
        kind=spec.kind,
        warp_mode=spec.warp_mode,
        init_coeffs=init_clipped,
        fit_shift=fit_shift,
        bounds_lo=lo_b,
        bounds_hi=hi_b,
        clip_non_negative=eff_clip,
        apply_shared_warp_to_gs=bool(spec.apply_shared_warp_to_gs),
        label=label,
        source_path=source_path,
        _interp=interp,
        r_init=r_init,
    )


def _normalise_zero_windows(
    zero_windows: Mapping[int | str, Any] | None,
    species_labels: Sequence[str],
    target_probe: np.ndarray,
) -> tuple[dict[int, list[tuple[float, float]]], np.ndarray | None]:
    """Parse per-species zero-absorption windows into a ``(Np, n_kinetic)`` boolean mask."""
    if not zero_windows:
        return {}, None
    if not isinstance(zero_windows, Mapping):
        raise TypeError("zero_windows must be a mapping {species_key: (lo, hi) or [(lo, hi), ...]}")

    tp = np.asarray(target_probe, dtype=float).ravel()
    n_kin = len(species_labels)
    resolved: dict[int, list[tuple[float, float]]] = {}
    mask = np.zeros((tp.size, n_kin), dtype=bool)

    for key, raw_win in zero_windows.items():
        idx = _resolve_species_key(key, species_labels)
        if raw_win is None:
            continue
        if (
            isinstance(raw_win, (tuple, list))
            and len(raw_win) == 2
            and np.ndim(raw_win[0]) == 0
            and np.ndim(raw_win[1]) == 0
        ):
            pairs = [raw_win]
        else:
            pairs = list(raw_win)
        norm_pairs: list[tuple[float, float]] = []
        for pair in pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Invalid zero window {pair!r} for species {species_labels[idx]!r}")
            lo, hi = sorted((float(pair[0]), float(pair[1])))
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError(f"Zero window bounds must be finite, got {pair!r}")
            norm_pairs.append((lo, hi))
            mask[:, idx] |= (tp >= lo) & (tp <= hi)
        if norm_pairs:
            resolved[idx] = norm_pairs

    return (resolved, mask) if resolved else ({}, None)


def _normalise_sign_mask(
    sign_mask: Sequence[int] | Mapping[int | str, int] | None,
    species_labels: Sequence[str],
) -> np.ndarray | None:
    if sign_mask is None:
        return None
    n_kin = len(species_labels)
    if isinstance(sign_mask, Mapping):
        arr = np.zeros(n_kin, dtype=int)
        for key, val in sign_mask.items():
            idx = _resolve_species_key(key, species_labels)
            arr[idx] = int(np.sign(int(val)))
        return arr if np.any(arr != 0) else None
    arr = np.asarray(sign_mask, dtype=int).ravel()
    if arr.size < n_kin:
        arr = np.concatenate([arr, np.zeros(n_kin - arr.size, dtype=int)])
    elif arr.size > n_kin:
        arr = arr[:n_kin]
    return np.sign(arr)


@dataclass
class _WarpSlot:
    """One free warp block in the nonlinear parameter vector."""

    param_names: list[str]
    warp_mode: str
    init_coeffs: tuple[float, ...]
    lo: tuple[float, ...]
    hi: tuple[float, ...]
    species_indices: list[int]
    apply_to_gs: bool = False


@dataclass
class ResolvedSpectralConstraints:
    """Compiled per-dataset (or shared) spectral constraint bundle."""

    n_kinetic: int
    species_labels: list[str]
    target_probe: np.ndarray
    references: dict[int, _PreparedReference]
    zero_windows: dict[int, list[tuple[float, float]]]
    zero_mask: np.ndarray | None
    sign_mask: np.ndarray | None
    warp_slots: list[_WarpSlot]
    gs_raw: tuple[np.ndarray, np.ndarray] | None = None
    _gs_interp: Any = field(default=None, repr=False)

    @property
    def has_constraints(self) -> bool:
        return bool(self.references or self.zero_windows or self.sign_mask is not None)

    @property
    def n_warp_params(self) -> int:
        return sum(len(slot.param_names) for slot in self.warp_slots)

    def warp_param_names(self) -> list[str]:
        out: list[str] = []
        for slot in self.warp_slots:
            out.extend(slot.param_names)
        return out

    def warp_p0(self) -> np.ndarray:
        vals: list[float] = []
        for slot in self.warp_slots:
            vals.extend(slot.init_coeffs)
        return np.asarray(vals, dtype=float)

    def warp_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo: list[float] = []
        hi: list[float] = []
        for slot in self.warp_slots:
            lo.extend(slot.lo)
            hi.extend(slot.hi)
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)

    def evaluate_references(
        self,
        warp_vec: np.ndarray | None = None,
    ) -> tuple[dict[int, np.ndarray], np.ndarray | None]:
        """Evaluate current aligned reference vectors and optional warped GS spectrum."""
        ref_vecs: dict[int, np.ndarray] = {}
        coeffs_by_species: dict[int, tuple[float, ...]] = {}

        if warp_vec is not None and self.warp_slots:
            wv = np.asarray(warp_vec, dtype=float).ravel()
            cursor = 0
            for slot in self.warp_slots:
                k = len(slot.param_names)
                c_slot = tuple(float(v) for v in wv[cursor : cursor + k])
                cursor += k
                for sp_idx in slot.species_indices:
                    coeffs_by_species[sp_idx] = c_slot

        shared_coeffs: tuple[str, tuple[float, ...]] | None = None
        for slot in self.warp_slots:
            if slot.apply_to_gs and slot.species_indices:
                c_gs = coeffs_by_species.get(slot.species_indices[0], slot.init_coeffs)
                shared_coeffs = (slot.warp_mode, c_gs)
                break
        if shared_coeffs is None:
            for sp_idx, pref in self.references.items():
                if pref.fit_shift == "shared" and pref.apply_shared_warp_to_gs:
                    shared_coeffs = (pref.warp_mode, coeffs_by_species.get(sp_idx, pref.init_coeffs))
                    break

        for sp_idx, pref in self.references.items():
            c_use = coeffs_by_species.get(sp_idx, pref.init_coeffs)
            ref_vecs[sp_idx] = pref.evaluate(c_use)

        gs_warped: np.ndarray | None = None
        if shared_coeffs is not None and self._gs_interp is not None:
            w_mode, w_c = shared_coeffs
            x_ref = warp_probe_coordinates(self.target_probe, w_mode, w_c)
            g = np.asarray(self._gs_interp(x_ref), dtype=float)
            gs_warped = np.maximum(0.0, np.where(np.isfinite(g), g, 0.0))

        return ref_vecs, gs_warped

    def subset(self, active_kinetic_mask: np.ndarray) -> ResolvedSpectralConstraints:
        """Restrict constraints to a boolean subset of active kinetic columns."""
        mask = np.asarray(active_kinetic_mask, dtype=bool).ravel()
        old_to_new = {old: new for new, old in enumerate(np.flatnonzero(mask))}
        new_labels = [self.species_labels[i] for i in np.flatnonzero(mask)]
        new_refs = {old_to_new[k]: v for k, v in self.references.items() if k in old_to_new}
        new_zw = {old_to_new[k]: v for k, v in self.zero_windows.items() if k in old_to_new}
        new_zm = self.zero_mask[:, mask] if self.zero_mask is not None else None
        new_sm = self.sign_mask[mask] if self.sign_mask is not None else None
        return ResolvedSpectralConstraints(
            n_kinetic=len(new_labels),
            species_labels=new_labels,
            target_probe=self.target_probe,
            references=new_refs,
            zero_windows=new_zw,
            zero_mask=new_zm,
            sign_mask=new_sm,
            warp_slots=[],
            gs_raw=self.gs_raw,
            _gs_interp=self._gs_interp,
        )


def resolve_spectral_constraints(
    *,
    species_labels: Sequence[str],
    target_probe: np.ndarray | None,
    fixed_spectra: Mapping[int | str, Any] | None = None,
    zero_windows: Mapping[int | str, Any] | None = None,
    sign_mask: Sequence[int] | Mapping[int | str, int] | None = None,
    raw_dataset: Any = None,
    gs_spectrum: np.ndarray | None = None,
    param_prefix: str = "",
    n_pixels: int | None = None,
) -> ResolvedSpectralConstraints:
    """Validate and compile per-species reference spectra, warps, sign & zero windows."""
    labels = [str(s) for s in species_labels]
    n_kin = len(labels)
    tp = (
        np.asarray(target_probe, dtype=float).ravel()
        if target_probe is not None
        else None
    )

    if tp is None and zero_windows:
        raise ValueError("fixed_spectra with physical coordinates or zero_windows requires a dataset or probe=... axis.")

    if tp is None and fixed_spectra and n_pixels is not None:
        can_use_pixel_grid = True
        for raw_val in fixed_spectra.values():
            spec_obj = raw_val if isinstance(raw_val, ReferenceSpectrumSpec) else ReferenceSpectrumSpec(raw_val)
            src = spec_obj.spectrum
            if (
                spec_obj.probe is not None
                or spec_obj.warp_mode == "reciprocal"
                or isinstance(src, (str, Path, tuple))
                or np.asarray(src).ndim != 1
                or np.asarray(src).size != int(n_pixels)
            ):
                can_use_pixel_grid = False
                break
        if can_use_pixel_grid:
            tp = np.arange(int(n_pixels), dtype=float)

    refs: dict[int, _PreparedReference] = {}
    if fixed_spectra:
        if not isinstance(fixed_spectra, Mapping):
            raise TypeError("fixed_spectra must be a mapping {species_key: ReferenceSpectrumSpec | spectrum}")
        if tp is None:
            raise ValueError(
                "fixed_spectra with physical coordinates or zero_windows requires a dataset or probe=... axis."
            )
        for key, raw_val in fixed_spectra.items():
            sp_idx = _resolve_species_key(key, labels)
            if sp_idx in refs:
                raise ValueError(f"Duplicate fixed_spectra entry for species {labels[sp_idx]!r}")
            refs[sp_idx] = _prepare_reference(
                sp_idx, labels[sp_idx], raw_val, tp, raw_dataset=raw_dataset
            )

    if tp is None and zero_windows:
        raise ValueError("fixed_spectra with physical coordinates or zero_windows requires a dataset or probe=... axis.")
    zw_dict, zw_mask = (
        _normalise_zero_windows(zero_windows, labels, tp)
        if tp is not None
        else ({}, None)
    )
    sm_arr = _normalise_sign_mask(sign_mask, labels)

    # Check conflicts between pinned references and zero_windows / sign_mask
    for sp_idx in refs:
        if sp_idx in zw_dict:
            raise ValueError(
                f"Species {labels[sp_idx]!r} cannot have both a pinned reference spectrum and zero_windows."
            )
        if sm_arr is not None and int(sm_arr[sp_idx]) != 0:
            raise ValueError(
                f"Species {labels[sp_idx]!r} cannot combine a pinned reference spectrum with sign_mask; "
                "use ReferenceSpectrumSpec(..., scale='non_negative') instead."
            )

    # Build warp parameter slots
    warp_slots: list[_WarpSlot] = []
    shared_refs = [(idx, pref) for idx, pref in sorted(refs.items()) if pref.fit_shift == "shared"]
    if shared_refs:
        modes = {pref.warp_mode for _, pref in shared_refs}
        if "reciprocal" in modes and len(modes - {"constant", "reciprocal"}) > 0:
            raise ValueError(
                "Shared probe calibration cannot mix warp_mode='reciprocal' with 'linear' or 'quadratic'."
            )
        if "quadratic" in modes:
            shared_mode = "quadratic"
        elif "linear" in modes:
            shared_mode = "linear"
        elif "reciprocal" in modes:
            shared_mode = "reciprocal"
        else:
            shared_mode = "constant"

        lead_pref = next(
            (p for _, p in shared_refs if p.warp_mode == shared_mode and any(c != 0.0 for c in p.init_coeffs)),
            next((p for _, p in shared_refs if p.warp_mode == shared_mode), shared_refs[0][1]),
        )
        n_w = warp_coeff_count(shared_mode)
        init_c = _normalise_shift_coeffs(lead_pref.init_coeffs, shared_mode)
        lo_c, hi_c = default_warp_bounds(
            tp, shared_mode, init_c, lead_pref.spec.shift_bounds
        )
        if n_w == 1:
            pnames = [f"{param_prefix}probe_shift"]
        else:
            pnames = [f"{param_prefix}probe_shift_c{m}" for m in range(n_w)]
        warp_slots.append(
            _WarpSlot(
                param_names=pnames,
                warp_mode=shared_mode,
                init_coeffs=init_c,
                lo=lo_c,
                hi=hi_c,
                species_indices=[idx for idx, _ in shared_refs],
                apply_to_gs=any(p.apply_shared_warp_to_gs for _, p in shared_refs),
            )
        )

    for sp_idx, pref in sorted(refs.items()):
        if pref.fit_shift is True:
            n_w = warp_coeff_count(pref.warp_mode)
            if n_w == 1:
                pnames = [f"{param_prefix}shift_{pref.species_label}"]
            else:
                pnames = [f"{param_prefix}shift_{pref.species_label}_c{m}" for m in range(n_w)]
            warp_slots.append(
                _WarpSlot(
                    param_names=pnames,
                    warp_mode=pref.warp_mode,
                    init_coeffs=pref.init_coeffs,
                    lo=pref.bounds_lo,
                    hi=pref.bounds_hi,
                    species_indices=[sp_idx],
                    apply_to_gs=False,
                )
            )

    gs_raw_pair = None
    gs_interp = None
    if raw_dataset is not None and getattr(raw_dataset, "gs_raw", None) is not None:
        try:
            from ..io.reference import sort_and_dedup_reference

            gx, gy = raw_dataset.gs_raw
            gs_raw_pair = sort_and_dedup_reference(gx, gy)
        except Exception:
            gs_raw_pair = None
    elif gs_spectrum is not None and tp is not None:
        gs_arr = np.asarray(gs_spectrum, dtype=float).ravel()
        if gs_arr.size == tp.size:
            from ..io.reference import sort_and_dedup_reference

            gs_raw_pair = sort_and_dedup_reference(tp, gs_arr)

    if gs_raw_pair is not None and warp_slots and any(sl.apply_to_gs for sl in warp_slots):
        from scipy.interpolate import PchipInterpolator

        gs_interp = PchipInterpolator(gs_raw_pair[0], gs_raw_pair[1], extrapolate=False)

    return ResolvedSpectralConstraints(
        n_kinetic=n_kin,
        species_labels=labels,
        target_probe=tp if tp is not None else np.zeros(0, dtype=float),
        references=refs,
        zero_windows=zw_dict,
        zero_mask=zw_mask,
        sign_mask=sm_arr,
        warp_slots=warp_slots,
        gs_raw=gs_raw_pair,
        _gs_interp=gs_interp,
    )


@dataclass
class AmplitudeSolveResult:
    """Result of constrained / fixed-reference variable-projection solve."""

    S: np.ndarray
    R: np.ndarray
    gamma: dict[int, float]
    gamma_err: dict[int, float]
    n_amplitudes: int


def _solve_ks_system(
    G: np.ndarray,
    rhs: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> np.ndarray:
    """Solve the tiny ``K_s x K_s`` PSD normal system with optional bounds."""
    from scipy.linalg import lstsq
    from scipy.optimize import lsq_linear

    ks = rhs.size
    if ks == 0:
        return np.zeros(0, dtype=float)
    G_sym = 0.5 * (G + G.T)
    if np.all(np.isneginf(lb)) and np.all(np.isposinf(ub)):
        sol, _, _, _ = lstsq(G_sym, rhs, lapack_driver="gelsd")
        return np.asarray(sol, dtype=float).ravel()

    eigvals, eigvecs = np.linalg.eigh(G_sym)
    max_ev = float(np.max(eigvals)) if eigvals.size else 0.0
    if max_ev <= 0.0:
        return np.clip(np.zeros(ks, dtype=float), lb, ub)
    keep = eigvals > 1e-14 * max_ev
    if not np.any(keep):
        return np.clip(np.zeros(ks, dtype=float), lb, ub)
    lam = eigvals[keep]
    Q = eigvecs[:, keep]
    sqrt_lam = np.sqrt(lam)
    A = sqrt_lam[:, None] * Q.T
    b = (Q.T @ rhs) / sqrt_lam
    res = lsq_linear(A, b, bounds=(lb, ub))
    return np.asarray(res.x, dtype=float).ravel()


def _solve_pixel_bounded(
    Cw: np.ndarray,
    dw: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> np.ndarray:
    """Solve one pixel's bounded least-squares system."""
    from scipy.linalg import lstsq
    from scipy.optimize import lsq_linear, nnls

    if np.all(np.isneginf(lb)) and np.all(np.isposinf(ub)):
        sol, _, _, _ = lstsq(Cw, dw, lapack_driver="gelsd")
        return np.asarray(sol, dtype=float).ravel()
    if np.all(lb == 0.0) and np.all(np.isposinf(ub)):
        sol, _ = nnls(Cw, dw)
        return np.asarray(sol, dtype=float).ravel()
    res = lsq_linear(Cw, dw, bounds=(lb, ub))
    return np.asarray(res.x, dtype=float).ravel()


def solve_amplitudes_general(
    C: np.ndarray,
    D: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    constraints: ResolvedSpectralConstraints | None = None,
    ref_vectors: Mapping[int, np.ndarray] | None = None,
    sign_mask: np.ndarray | Sequence[int] | None = None,
    gsb_constraint: Any = None,
    gs_spectrum: np.ndarray | None = None,
    gs_scale: float | str | None = None,
    gs_stoichiometry: Any = None,
    n_kinetic: int | None = None,
    compute_cov: bool = False,
    dof: int | None = None,
    is_noise_weighted: bool | None = None,
    warn_rank_deficient: bool = False,
) -> AmplitudeSolveResult:
    """Unified O(Nd * Np) variable-projection amplitude solver.

    Handles unconstrained columns, fixed-amplitude and shape-pinned reference
    spectra (``"difference"`` and ``"absorption"``), per-species zero-absorption
    windows, sign constraints, and in-fit GSB positivity constraints.
    """
    from . import varpro
    from .groundstate import _resolve_stoichiometry

    C_mat = np.atleast_2d(np.asarray(C, dtype=float))
    D_mat = np.atleast_2d(np.asarray(D, dtype=float))
    Nd, Nc = C_mat.shape
    Np = D_mat.shape[1]

    if n_kinetic is None:
        if constraints is not None:
            n_kin = int(constraints.n_kinetic)
        elif gsb_constraint is not None:
            n_kin = Nc - int(max(0, gsb_constraint.n_artifact))
        else:
            n_kin = Nc
    else:
        n_kin = int(n_kinetic)
    n_kin = max(0, min(n_kin, Nc))

    refs = constraints.references if constraints is not None else {}
    zero_mask_kin = constraints.zero_mask if constraints is not None else None
    eff_sign = (
        constraints.sign_mask
        if (constraints is not None and constraints.sign_mask is not None)
        else (None if sign_mask is None else np.asarray(sign_mask, dtype=int).ravel())
    )

    # Fast path: completely unconstrained and no pinned references or GSB constraint
    if not refs and zero_mask_kin is None and eff_sign is None and gsb_constraint is None:
        S, R = varpro.project(C_mat, D_mat, weights, warn_rank_deficient=warn_rank_deficient)
        if weights is None:
            n_pts_pix = np.all(np.isfinite(D_mat), axis=0)
        else:
            w_arr = np.asarray(weights, dtype=float)
            if w_arr.ndim == 1:
                w_arr = w_arr[:, None]
            n_pts_pix = np.any(w_arr > 0, axis=0) if w_arr.shape[1] == Np else np.full(Np, np.any(w_arr > 0))
        active_c = np.any(np.abs(C_mat) > 1e-15, axis=0)
        n_amps = int(np.count_nonzero(n_pts_pix)) * int(np.count_nonzero(active_c))
        return AmplitudeSolveResult(S=S, R=R, gamma={}, gamma_err={}, n_amplitudes=n_amps)

    # Resolve ground-state bleach shift columns (GSBConstraint or kind="absorption" refs)
    abs_cols = np.zeros(n_kin, dtype=bool)
    if gsb_constraint is not None:
        for k in range(n_kin):
            pref = refs.get(k)
            if pref is None or pref.kind == "absorption":
                abs_cols[k] = True
    else:
        for k, pref in refs.items():
            if k < n_kin and pref.kind == "absorption":
                abs_cols[k] = True

    alpha = 0.0
    gs_vec: np.ndarray | None = None
    f_vec = np.ones(n_kin, dtype=float)

    if gsb_constraint is not None:
        gs_in = gs_spectrum if gs_spectrum is not None else gsb_constraint.gs_spectrum
        gs_vec = np.maximum(0.0, np.asarray(gs_in, dtype=float).ravel())
        if gs_vec.size != Np:
            raise ValueError(f"gs_spectrum length ({gs_vec.size}) does not match D pixels ({Np})")
        alpha = float(gsb_constraint.alpha)
        f_vec = _resolve_stoichiometry(gsb_constraint.f, n_kin)
    elif np.any(abs_cols) and gs_spectrum is not None:
        gs_arr = np.maximum(0.0, np.asarray(gs_spectrum, dtype=float).ravel())
        if gs_arr.size != Np:
            raise ValueError(f"gs_spectrum length ({gs_arr.size}) does not match D pixels ({Np})")
        if np.any(gs_arr > 0.0):
            if gs_scale is None or isinstance(gs_scale, str) or np.ndim(gs_scale) != 0:
                raise ValueError(
                    "ReferenceSpectrumSpec(..., kind='absorption') with a non-zero ground_state "
                    "requires a numeric scalar gs_scale (or use kind='difference')."
                )
            alpha = float(gs_scale)
            if alpha < 0.0 or not np.isfinite(alpha):
                raise ValueError(f"gs_scale must be finite and >= 0, got {gs_scale!r}")
            gs_vec = gs_arr
            f_vec = _resolve_stoichiometry(gs_stoichiometry, n_kin)

    if gs_vec is not None and alpha > 0.0 and np.any(abs_cols):
        f_abs = np.where(abs_cols, f_vec, 0.0)
        D_work = D_mat + (alpha * (C_mat[:, :n_kin] @ f_abs))[:, None] * gs_vec[None, :]
    else:
        D_work = D_mat.copy()

    # Validate weights and sanitize masked / non-finite entries in D_work
    weighted_fit = (weights is not None) if is_noise_weighted is None else bool(is_noise_weighted)
    if weights is None:
        finite_d = np.isfinite(D_work)
        if np.all(finite_d):
            w_eff: np.ndarray | None = None
            is_delay_only = True
            pixel_has_data = np.ones(Np, dtype=bool)
        else:
            w_eff = np.where(finite_d, 1.0, 0.0)
            D_work = np.where(finite_d, D_work, 0.0)
            is_delay_only = False
            pixel_has_data = np.any(finite_d, axis=0)
    else:
        w_eff = np.asarray(weights, dtype=float)
        if w_eff.ndim == 1:
            w_eff = w_eff[:, None]
        if not np.all(np.isfinite(w_eff)) or np.any(w_eff < 0):
            raise ValueError("weights must be finite and non-negative (they are 1/sigma)")
        if w_eff.shape[0] != Nd or w_eff.shape[1] not in (1, Np):
            raise ValueError(f"weights shape {w_eff.shape} does not match D shape {D_mat.shape}")
        D_work = np.where(w_eff > 0, np.nan_to_num(D_work, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        is_delay_only = w_eff.shape[1] == 1 or varpro._weights_are_delay_only(w_eff)
        if w_eff.shape[1] == 1:
            pixel_has_data = np.full(Np, bool(np.any(w_eff[:, 0] > 0)), dtype=bool)
        else:
            pixel_has_data = np.any(w_eff > 0, axis=0)

    # Partition columns: fixed-amplitude, shape-pinned, free
    idx_fix: list[int] = []
    idx_shape: list[int] = []
    idx_free: list[int] = []

    for k in range(Nc):
        pref = refs.get(k) if k < n_kin else None
        if pref is None:
            idx_free.append(k)
        elif pref.scale_mode == "fixed":
            idx_fix.append(k)
        else:
            idx_shape.append(k)

    S_work = np.zeros((Np, Nc), dtype=float)
    gamma_out: dict[int, float] = {}
    gamma_err_out: dict[int, float] = {}

    def _ref_vec(k: int) -> np.ndarray:
        if ref_vectors is not None and k in ref_vectors:
            return np.asarray(ref_vectors[k], dtype=float).ravel()
        return refs[k].r_init

    # Pre-subtract fixed-amplitude columns
    D_rem = D_work
    if idx_fix:
        for k in idx_fix:
            sc = float(refs[k].fixed_scale or 0.0)
            r_k = _ref_vec(k)
            S_work[:, k] = sc * r_k
            gamma_out[k] = sc
            gamma_err_out[k] = float("nan")
        C_fix = C_mat[:, idx_fix]
        S_fix = S_work[:, idx_fix]
        D_rem = D_work - C_fix @ S_fix.T

    # Build bounds for free columns (zero_windows + sign_mask + gsb_constraint)
    lb_free = np.full(len(idx_free), -np.inf, dtype=float)
    ub_free = np.full(len(idx_free), np.inf, dtype=float)
    if gsb_constraint is not None:
        for pos, k in enumerate(idx_free):
            if k < n_kin:
                s_val = int(eff_sign[k]) if (eff_sign is not None and k < eff_sign.size) else 1
                s_eff = s_val if s_val != 0 else 1
                if s_eff > 0:
                    lb_free[pos] = 0.0
                else:
                    ub_free[pos] = 0.0
    elif eff_sign is not None:
        for pos, k in enumerate(idx_free):
            if k < eff_sign.size:
                if eff_sign[k] > 0:
                    lb_free[pos] = 0.0
                elif eff_sign[k] < 0:
                    ub_free[pos] = 0.0

    has_free_ineq = bool(np.any(np.isfinite(lb_free)) or np.any(np.isfinite(ub_free)))

    # Active free columns mask per pixel [Np, len(idx_free)]
    col_norms = np.linalg.norm(C_mat, axis=0)
    free_col_active = np.array([col_norms[k] > 1e-15 for k in idx_free], dtype=bool)
    if zero_mask_kin is not None and idx_free:
        free_zero = np.zeros((Np, len(idx_free)), dtype=bool)
        for pos, k in enumerate(idx_free):
            if k < n_kin:
                free_zero[:, pos] = zero_mask_kin[:, k]
    else:
        free_zero = np.zeros((Np, len(idx_free)), dtype=bool)

    active_free_pix = (~free_zero) & free_col_active[None, :]

    # Active shape-pinned columns
    act_shape: list[int] = []
    R_raw_list: list[np.ndarray] = []
    R_hat_list: list[np.ndarray] = []
    r_norms: list[float] = []
    shape_lb: list[float] = []
    shape_ub: list[float] = []
    for k in idx_shape:
        r_k = _ref_vec(k)
        rn = float(np.linalg.norm(r_k))
        if col_norms[k] <= 1e-15 or rn <= 1e-15:
            gamma_out[k] = 0.0
            gamma_err_out[k] = float("nan")
            continue
        act_shape.append(k)
        R_raw_list.append(r_k)
        R_hat_list.append(r_k / rn)
        r_norms.append(rn)
        if refs[k].scale_mode == "non_negative":
            shape_lb.append(0.0)
            shape_ub.append(np.inf)
        else:
            shape_lb.append(-np.inf)
            shape_ub.append(np.inf)

    Ks = len(act_shape)
    R_raw_mat = np.column_stack(R_raw_list) if Ks > 0 else np.zeros((Np, 0), dtype=float)
    R_hat_mat = np.column_stack(R_hat_list) if Ks > 0 else np.zeros((Np, 0), dtype=float)
    r_norm_arr = np.asarray(r_norms, dtype=float)
    lb_g = np.asarray(shape_lb, dtype=float)
    ub_g = np.asarray(shape_ub, dtype=float)

    # Exact amplitude DoFs
    n_amps = Ks
    for pos, _k in enumerate(idx_free):
        if free_col_active[pos]:
            n_amps += int(np.count_nonzero(pixel_has_data & active_free_pix[:, pos]))

    # Helper to solve grouped Path A / Path B (exact Schur complement without inequality bounds)
    def _solve_schur_grouped(
        active_mask_free: np.ndarray,
        fixed_free_vals: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact O(Nd * Np) Schur-complement solve for (gamma_tilde, S_free, G_schur)."""
        D_cur = D_rem
        if fixed_free_vals is not None and idx_free:
            # Subtract any boundary-clamped free variables (used by active-set polish)
            clamp_mask = (~active_mask_free) & (~free_zero) & free_col_active[None, :]
            if np.any(clamp_mask):
                S_clamped = np.where(clamp_mask, fixed_free_vals, 0.0)
                D_cur = D_rem - C_mat[:, idx_free] @ S_clamped.T

        S_free_out = (
            fixed_free_vals.copy()
            if fixed_free_vals is not None
            else np.zeros((Np, len(idx_free)), dtype=float)
        )

        # Group pixels by unique active-free-column bitmask
        groups: dict[bytes, list[int]] = {}
        for p in range(Np):
            key = active_mask_free[p].tobytes()
            groups.setdefault(key, []).append(p)

        G_tot = np.zeros((Ks, Ks), dtype=float)
        rhs_tot = np.zeros(Ks, dtype=float)
        group_cache: list[tuple[np.ndarray, np.ndarray, Any]] = []

        C_sh = C_mat[:, act_shape] if Ks > 0 else np.zeros((Nd, 0), dtype=float)

        for pix_list in groups.values():
            pix = np.asarray(pix_list, dtype=int)
            f_mask = active_mask_free[pix[0]]
            f_cols = [idx_free[j] for j in np.flatnonzero(f_mask)]
            n_f = len(f_cols)

            if is_delay_only:
                w1 = w_eff[:, :1] if w_eff is not None else None
                D_g = w1 * D_cur[:, pix] if w1 is not None else D_cur[:, pix]
                C_sh_g = w1 * C_sh if (w1 is not None and Ks > 0) else C_sh

                if n_f > 0:
                    C_f = C_mat[:, f_cols]
                    cf_norms = np.maximum(np.linalg.norm(C_f, axis=0), 1e-15)
                    C_f_sc = (w1 * (C_f / cf_norms[None, :])) if w1 is not None else (C_f / cf_norms[None, :])
                    U, svals, Vt = np.linalg.svd(C_f_sc, full_matrices=False)
                    tol = max(Nd, n_f) * np.finfo(float).eps * (float(svals[0]) if svals.size else 1.0)
                    keep = svals > tol
                    U_r = U[:, keep]
                    s_r = svals[keep]
                    Vt_r = Vt[keep, :]
                    B_g = C_sh_g - U_r @ (U_r.T @ C_sh_g) if Ks > 0 else C_sh_g
                else:
                    cf_norms = np.zeros(0, dtype=float)
                    U_r = np.zeros((Nd, 0), dtype=float)
                    s_r = np.zeros(0, dtype=float)
                    Vt_r = np.zeros((0, 0), dtype=float)
                    B_g = C_sh_g

                if Ks > 0:
                    Rh_pix = R_hat_mat[pix, :]
                    G_tot += (B_g.T @ B_g) * (Rh_pix.T @ Rh_pix)
                    BTD = B_g.T @ D_g  # [Ks, N_pix]
                    rhs_tot += np.sum(BTD * Rh_pix.T, axis=1)

                group_cache.append((pix, np.flatnonzero(f_mask), ("svd", w1, cf_norms, U_r, s_r, Vt_r)))
            else:
                assert w_eff is not None
                W_pix = w_eff[:, pix].T  # [N_pix, Nd]
                Dw_pix = W_pix * D_cur[:, pix].T  # [N_pix, Nd]
                Csh_w = W_pix[:, :, None] * C_sh[None, :, :] if Ks > 0 else None  # [N_pix, Nd, Ks]

                if n_f > 0:
                    C_f = C_mat[:, f_cols]
                    cf_norms = np.maximum(np.linalg.norm(C_f, axis=0), 1e-15)
                    C_f_sc = C_f / cf_norms[None, :]
                    Cw = W_pix[:, :, None] * C_f_sc[None, :, :]  # [N_pix, Nd, n_f]
                    if Nd >= n_f:
                        Q, R_qr = np.linalg.qr(Cw)
                        diag = np.abs(np.einsum("pcc->pc", R_qr))
                        max_d = np.max(diag, axis=1)
                        good = (max_d > 0) & np.all(diag > 1e-12 * np.maximum(max_d, 1e-15)[:, None], axis=1)
                    else:
                        Q = None
                        R_qr = None
                        good = np.zeros(pix.size, dtype=bool)

                    if Ks > 0:
                        assert Csh_w is not None
                        B_p = np.empty_like(Csh_w)
                        if np.any(good) and Q is not None:
                            Qg = Q[good]
                            QtC = np.einsum("pnk,pnc->pkc", Qg, Csh_w[good])
                            B_p[good] = Csh_w[good] - np.einsum("pnk,pkc->pnc", Qg, QtC)
                        if np.any(~good):
                            for loc in np.flatnonzero(~good):
                                Cw_p = Cw[loc]
                                if not np.any(Cw_p):
                                    B_p[loc] = Csh_w[loc]
                                    continue
                                U_p, sv_p, _ = np.linalg.svd(Cw_p, full_matrices=False)
                                tol_p = max(Nd, n_f) * np.finfo(float).eps * (float(sv_p[0]) if sv_p.size else 1.0)
                                U_pr = U_p[:, sv_p > tol_p]
                                B_p[loc] = Csh_w[loc] - U_pr @ (U_pr.T @ Csh_w[loc])
                else:
                    cf_norms = np.zeros(0, dtype=float)
                    Q = None
                    R_qr = None
                    good = np.ones(pix.size, dtype=bool)
                    B_p = Csh_w

                if Ks > 0:
                    assert B_p is not None
                    Rh_pix = R_hat_mat[pix, :]  # [N_pix, Ks]
                    BtB_p = np.einsum("pni,pnj->pij", B_p, B_p)  # [N_pix, Ks, Ks]
                    RR_p = Rh_pix[:, :, None] * Rh_pix[:, None, :]  # [N_pix, Ks, Ks]
                    G_tot += np.sum(BtB_p * RR_p, axis=0)
                    Btd_p = np.einsum("pni,pn->pi", B_p, Dw_pix)  # [N_pix, Ks]
                    rhs_tot += np.sum(Btd_p * Rh_pix, axis=0)

                group_cache.append((pix, np.flatnonzero(f_mask), ("qr", W_pix, cf_norms, Q, R_qr, good)))

        gamma_tilde = _solve_ks_system(G_tot, rhs_tot, lb_g, ub_g) if Ks > 0 else np.zeros(0, dtype=float)

        # Back-substitute S_free
        if Ks > 0:
            gamma_tmp = gamma_tilde / r_norm_arr
            S_sh_tmp = R_raw_mat * gamma_tmp[None, :]
            D_after = D_cur - C_sh @ S_sh_tmp.T
        else:
            D_after = D_cur

        for pix, f_pos, info in group_cache:
            if f_pos.size == 0:
                continue
            kind_tok = info[0]
            if kind_tok == "svd":
                _, w1, cf_norms, U_r, s_r, Vt_r = info
                if s_r.size == 0:
                    continue
                D_after_g = w1 * D_after[:, pix] if w1 is not None else D_after[:, pix]
                coeff = (U_r.T @ D_after_g) / s_r[:, None]
                S_sc = (Vt_r.T @ coeff).T  # [N_pix, n_f]
                S_free_out[np.ix_(pix, f_pos)] = S_sc / cf_norms[None, :]
            else:
                _, W_pix, cf_norms, Q, R_qr, good = info
                Dw_after = W_pix * D_after[:, pix].T
                S_g = np.zeros((pix.size, f_pos.size), dtype=float)
                if np.any(good) and Q is not None and R_qr is not None:
                    rhs_g = np.einsum("pnk,pn->pk", Q[good], Dw_after[good])
                    S_g[good] = np.linalg.solve(R_qr[good], rhs_g[..., None])[..., 0] / cf_norms[None, :]
                if np.any(~good):
                    from scipy.linalg import lstsq

                    f_cols = [idx_free[j] for j in f_pos]
                    C_f_sc = C_mat[:, f_cols] / cf_norms[None, :]
                    for loc in np.flatnonzero(~good):
                        Cw_p = W_pix[loc, :, None] * C_f_sc
                        if np.any(Cw_p):
                            sol_p, _, _, _ = lstsq(Cw_p, Dw_after[loc], lapack_driver="gelsd")
                            S_g[loc] = sol_p / cf_norms
                S_free_out[np.ix_(pix, f_pos)] = S_g

        return gamma_tilde, S_free_out, G_tot

    G_cov: np.ndarray | None = None
    gamma_tilde_final = np.zeros(Ks, dtype=float)

    if not has_free_ineq:
        gamma_tilde_final, S_free, G_cov = _solve_schur_grouped(active_free_pix)
    else:
        # Path C: inequality bounds on free columns (sign_mask / GSBConstraint)
        S_free = np.zeros((Np, len(idx_free)), dtype=float)
        if Ks == 0:
            for p in range(Np):
                f_pos = np.flatnonzero(active_free_pix[p])
                if f_pos.size == 0:
                    continue
                f_cols = [idx_free[j] for j in f_pos]
                if w_eff is None:
                    Cw_p = C_mat[:, f_cols]
                    dw_p = D_rem[:, p]
                else:
                    wp = w_eff[:, 0] if w_eff.shape[1] == 1 else w_eff[:, p]
                    m = wp > 0
                    if not np.any(m):
                        continue
                    Cw_p = wp[m, None] * C_mat[np.ix_(m, f_cols)]
                    dw_p = wp[m] * D_rem[m, p]
                S_free[p, f_pos] = _solve_pixel_bounded(Cw_p, dw_p, lb_free[f_pos], ub_free[f_pos])
        else:
            # Warm start gamma from unconstrained Schur complement, then BCD + active-set polish
            gamma_tilde, S_free, G_cov = _solve_schur_grouped(active_free_pix)
            C_sh = C_mat[:, act_shape]
            C_fr = C_mat[:, idx_free] if idx_free else np.zeros((Nd, 0), dtype=float)

            def _eval_obj(g_t: np.ndarray, S_f: np.ndarray) -> float:
                g_raw = g_t / r_norm_arr
                D_hat = (C_sh * g_raw[None, :]) @ R_raw_mat.T
                if idx_free:
                    D_hat = D_hat + C_fr @ S_f.T
                res = D_rem - D_hat
                if w_eff is not None:
                    res = res * w_eff
                return 0.5 * float(np.sum(res * res))

            prev_obj = np.inf
            for _it in range(60):
                g_cur = gamma_tilde / r_norm_arr
                D_for_free = D_rem - (C_sh * g_cur[None, :]) @ R_raw_mat.T
                if idx_free:
                    for p in range(Np):
                        f_pos = np.flatnonzero(active_free_pix[p])
                        if f_pos.size == 0:
                            S_free[p, :] = 0.0
                            continue
                        f_cols = [idx_free[j] for j in f_pos]
                        if w_eff is None:
                            Cw_p = C_mat[:, f_cols]
                            dw_p = D_for_free[:, p]
                        else:
                            wp = w_eff[:, 0] if w_eff.shape[1] == 1 else w_eff[:, p]
                            m = wp > 0
                            if not np.any(m):
                                S_free[p, :] = 0.0
                                continue
                            Cw_p = wp[m, None] * C_mat[np.ix_(m, f_cols)]
                            dw_p = wp[m] * D_for_free[m, p]
                        S_free[p, f_pos] = _solve_pixel_bounded(Cw_p, dw_p, lb_free[f_pos], ub_free[f_pos])

                # Update gamma given S_free
                D_for_g = D_rem - (C_fr @ S_free.T if idx_free else 0.0)
                if w_eff is None:
                    C_sh_w = C_sh
                    G_g = (C_sh_w.T @ C_sh_w) * (R_hat_mat.T @ R_hat_mat)
                    rhs_g = np.sum((C_sh_w.T @ D_for_g) * R_hat_mat.T, axis=1)
                elif is_delay_only:
                    w1 = w_eff[:, :1]
                    C_sh_w = w1 * C_sh
                    G_g = (C_sh_w.T @ C_sh_w) * (R_hat_mat.T @ R_hat_mat)
                    rhs_g = np.sum((C_sh_w.T @ (w1 * D_for_g)) * R_hat_mat.T, axis=1)
                else:
                    Csh_w = w_eff.T[:, :, None] * C_sh[None, :, :]
                    BtB_p = np.einsum("pni,pnj->pij", Csh_w, Csh_w)
                    RR_p = R_hat_mat[:, :, None] * R_hat_mat[:, None, :]
                    G_g = np.sum(BtB_p * RR_p, axis=0)
                    Dw_g = (w_eff * D_for_g).T
                    Btd_p = np.einsum("pni,pn->pi", Csh_w, Dw_g)
                    rhs_g = np.sum(Btd_p * R_hat_mat, axis=0)

                gamma_new = _solve_ks_system(G_g, rhs_g, lb_g, ub_g)
                obj = _eval_obj(gamma_new, S_free)
                dg = float(np.max(np.abs(gamma_new - gamma_tilde)))
                scale_g = max(1.0, float(np.max(np.abs(gamma_new))))
                gamma_tilde = gamma_new
                if abs(prev_obj - obj) <= 1e-12 * max(1.0, obj) and dg <= 1e-10 * scale_g:
                    break
                prev_obj = obj

            # Active-set Schur polish for smooth finite-difference Jacobians
            if idx_free:
                tol_act = 1e-10
                interior_mask = active_free_pix.copy()
                for pos in range(len(idx_free)):
                    if np.isfinite(lb_free[pos]):
                        interior_mask[:, pos] &= S_free[:, pos] > lb_free[pos] + tol_act
                    if np.isfinite(ub_free[pos]):
                        interior_mask[:, pos] &= S_free[:, pos] < ub_free[pos] - tol_act
                g_pol, S_pol, G_pol = _solve_schur_grouped(interior_mask, fixed_free_vals=S_free)
                feasible = True
                for pos in range(len(idx_free)):
                    if np.isfinite(lb_free[pos]) and np.any(S_pol[:, pos] < lb_free[pos] - 1e-9):
                        feasible = False
                        break
                    if np.isfinite(ub_free[pos]) and np.any(S_pol[:, pos] > ub_free[pos] + 1e-9):
                        feasible = False
                        break
                if feasible and _eval_obj(g_pol, S_pol) <= _eval_obj(gamma_tilde, S_free) + 1e-12:
                    gamma_tilde = g_pol
                    S_free = S_pol
                    G_cov = G_pol
                else:
                    G_cov = G_g
            else:
                G_cov = G_g

            gamma_tilde_final = gamma_tilde

    # Assemble S_work
    if idx_free:
        S_work[:, idx_free] = S_free
    if Ks > 0:
        gamma_vals = gamma_tilde_final / r_norm_arr
        for i, k in enumerate(act_shape):
            g_k = float(gamma_vals[i])
            gamma_out[k] = g_k
            S_work[:, k] = g_k * R_raw_mat[:, i]

    # Map back from absolute ESA space to difference spectra
    S_diff = S_work.copy()
    if gs_vec is not None and alpha > 0.0 and np.any(abs_cols):
        for k in np.flatnonzero(abs_cols):
            S_diff[:, k] -= alpha * gs_vec * f_vec[k]

    R_unweighted = D_mat - C_mat @ S_diff.T

    # Conditional 1-sigma uncertainty for shape-pinned multipliers
    if compute_cov and Ks > 0 and G_cov is not None:
        interior_g = np.ones(Ks, dtype=bool)
        for i in range(Ks):
            if np.isfinite(lb_g[i]) and gamma_tilde_final[i] <= lb_g[i] + 1e-11:
                interior_g[i] = False
        if np.any(interior_g):
            G_sub = 0.5 * (G_cov[np.ix_(interior_g, interior_g)] + G_cov[np.ix_(interior_g, interior_g)].T)
            try:
                inv_G = np.linalg.inv(G_sub)
                if weighted_fit:
                    s2 = 1.0
                else:
                    res_w = R_unweighted if w_eff is None else (R_unweighted * w_eff)
                    res_w = np.nan_to_num(res_w, nan=0.0)
                    ssr = float(np.sum(res_w * res_w))
                    eff_dof = max(int(dof) if dof is not None else max(int(D_mat.size) - n_amps, 1), 1)
                    s2 = ssr / eff_dof
                diag_var = np.diag(inv_G) * s2
                sub_indices = np.flatnonzero(interior_g)
                for loc, i in enumerate(sub_indices):
                    k = act_shape[i]
                    v = float(diag_var[loc])
                    gamma_err_out[k] = float(np.sqrt(v) / r_norm_arr[i]) if (np.isfinite(v) and v >= 0.0) else float("nan")
            except np.linalg.LinAlgError:
                for k in act_shape:
                    gamma_err_out[k] = float("nan")
        for k in act_shape:
            if k not in gamma_err_out:
                gamma_err_out[k] = float("nan")
    else:
        for k in act_shape:
            gamma_err_out[k] = float("nan")

    return AmplitudeSolveResult(
        S=S_diff,
        R=R_unweighted,
        gamma=gamma_out,
        gamma_err=gamma_err_out,
        n_amplitudes=n_amps,
    )


def build_fixed_spectra_info(
    constraints: ResolvedSpectralConstraints | None,
    solve_res: AmplitudeSolveResult,
    *,
    warp_params: np.ndarray | None = None,
    warp_errs: np.ndarray | None = None,
) -> dict[int, dict[str, Any]] | None:
    """Build JSON-serializable provenance dict for pinned spectra."""
    if constraints is None or not constraints.references:
        return None

    slot_vals: dict[int, tuple[tuple[float, ...], tuple[float | None, ...]]] = {}
    if warp_params is not None and constraints.warp_slots:
        wp = np.asarray(warp_params, dtype=float).ravel()
        we = (
            np.asarray(warp_errs, dtype=float).ravel()
            if warp_errs is not None
            else np.full(wp.size, np.nan, dtype=float)
        )
        cursor = 0
        for slot in constraints.warp_slots:
            k = len(slot.param_names)
            vals = tuple(float(v) for v in wp[cursor : cursor + k])
            errs = tuple(
                None if (cursor + m >= we.size or not np.isfinite(we[cursor + m])) else float(we[cursor + m])
                for m in range(k)
            )
            cursor += k
            for sp_idx in slot.species_indices:
                slot_vals[sp_idx] = (vals, errs)

    info: dict[int, dict[str, Any]] = {}
    for k, pref in sorted(constraints.references.items()):
        c_final, c_errs = slot_vals.get(
            k, (pref.init_coeffs, tuple([None] * len(pref.init_coeffs)))
        )
        summary = effective_shift_summary(constraints.target_probe, pref.warp_mode, c_final)
        sc_val = solve_res.gamma.get(k, float(pref.fixed_scale) if pref.fixed_scale is not None else 1.0)
        sc_err = solve_res.gamma_err.get(k, float("nan"))
        info[int(k)] = {
            "species_index": int(k),
            "species_label": str(pref.species_label),
            "scale_mode": str(pref.scale_mode),
            "scale": float(sc_val),
            "scale_err": None if not np.isfinite(sc_err) else float(sc_err),
            "kind": str(pref.kind),
            "warp_mode": str(pref.warp_mode),
            "fit_shift": pref.fit_shift,
            "shift_coeffs": [float(v) for v in c_final],
            "shift_errs": list(c_errs),
            "shift_init": [float(v) for v in pref.init_coeffs],
            "shift_bounds": [[float(a), float(b)] for a, b in zip(pref.bounds_lo, pref.bounds_hi, strict=True)],
            "shift_summary": summary,
            "apply_shared_warp_to_gs": bool(pref.apply_shared_warp_to_gs),
            "clip_non_negative": bool(pref.clip_non_negative),
            "label": pref.label,
            "source_path": pref.source_path,
        }
    return info
