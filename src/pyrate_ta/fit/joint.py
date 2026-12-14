"""Joint multi-dataset global and target fitting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..log import get_logger
from ..results.fits import GlobalFit, TargetFit
from ..results.joint_fits import (
    JointGlobalFit,
    JointTargetFit,
    sandwich_covariance_from_jacobian,
)
from .cost import FitStatistic, Weights, build_weights, residual_vector
from .driver import FitReport, _bounds_hit
from .prepare import ProblemData, is_dataset, prepare

logger = get_logger(__name__)

_SI_TIME_SECONDS: dict[str, float] = {
    "fs": 1e-15,
    "ps": 1e-12,
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
}

_BOUNDED_METHODS = ("trf", "dogbox")


@dataclass(frozen=True)
class JointDatasetSpec:
    """Per-dataset configuration for joint multi-dataset fitting.

    Parameters
    ----------
    data : pymorgan.Dataset1D or numpy.ndarray
        Dataset object or plain 2D array ``(Nd, Np)``.
    t, probe, sigma : array_like, optional
        Delay axis, probe axis, and per-point noise when ``data`` is a plain array.
    label : str, optional
        Human-readable label shown in reports, summaries, and export filenames.
    detector : int, default 0
        Detector channel index when ``data`` is a multi-detector ``Dataset1D``.
    delay_range, probe_range : tuple of (float, float), optional
        Per-dataset delay or probe restriction overriding top-level limits.
    t_min : float, optional
        Early-delay clipping threshold in this dataset's time unit (excludes ``t < t_min``).
    c0 : sequence of float, optional
        Custom initial compartment populations at ``t0``.
    t0, irf_fwhm : float, optional
        Per-dataset time-zero and Gaussian IRF width overrides.
    coherent_artifact : bool, optional
        Whether to append coherent-artefact columns on this dataset.
    eta : float, optional
        Initial (or fixed) per-dataset amplitude scale factor when ``spectra_mode="shared"``.
    weight_scale : float, default 1.0
        Manual relative weight multiplier applied to this dataset's residuals.
    ground_state, em_spectrum : array_like, optional
        Per-dataset steady-state reference spectra for GSB/SE recovery or constraints.
    gs_scale : float or str, optional
        Per-dataset ground-state bleach scale override.
    """

    data: Any
    t: np.ndarray | None = None
    probe: np.ndarray | None = None
    sigma: np.ndarray | None = None
    label: str | None = None
    detector: int = 0
    delay_range: tuple[float, float] | None = None
    probe_range: tuple[float, float] | None = None
    t_min: float | None = None
    c0: Sequence[float] | np.ndarray | None = None
    t0: float | None = None
    irf_fwhm: float | None = None
    coherent_artifact: bool | None = None
    eta: float | None = None
    weight_scale: float = 1.0
    ground_state: np.ndarray | None = None
    em_spectrum: np.ndarray | None = None
    gs_scale: float | str | None = None
    fixed_spectra: Any = None
    zero_windows: Any = None
    sign_mask: Any = None


def _normalise_time_unit(unit: str | None) -> str:
    if not unit:
        return ""
    tok = (
        str(unit)
        .strip()
        .replace("$", "")
        .replace("\\mathrm", "")
        .replace("\\mu", "u")
        .replace("{", "")
        .replace("}", "")
        .replace(" ", "")
        .lower()
    )
    if tok == "sec" or tok == "seconds":
        return "s"
    return tok


def _normalise_probe_unit(unit: str | None) -> str:
    if not unit:
        return ""
    return (
        str(unit)
        .strip()
        .replace("$", "")
        .replace("\\mathrm", "")
        .replace("⁻¹", "-1")
        .replace("{", "")
        .replace("}", "")
        .replace("^", "")
        .replace(" ", "")
        .lower()
    )


def _is_range_pair(val: Any) -> bool:
    if val is None or not isinstance(val, (tuple, list)) or len(val) != 2:
        return False
    a, b = val
    scalar_or_none = (type(None), int, float, np.integer, np.floating)
    return isinstance(a, scalar_or_none) and isinstance(b, scalar_or_none)


def _broadcast_ranges(val: Any, m: int, name: str) -> list[Any]:
    if val is None or _is_range_pair(val):
        return [val] * m
    if isinstance(val, (list, tuple)):
        if len(val) == m:
            return list(val)
        raise ValueError(f"{name} has {len(val)} entries, expected {m}")
    raise ValueError(f"invalid {name}: {val!r}")


def _broadcast_scalar_or_seq(val: Any, m: int, name: str) -> list[Any]:
    if val is None or np.ndim(val) == 0 or isinstance(val, (str, bytes)):
        return [val] * m
    seq = list(val)
    if len(seq) != m:
        raise ValueError(f"{name} has {len(seq)} entries, expected {m}")
    return seq


def _broadcast_c0(val: Any, m: int, n_comp: int) -> list[np.ndarray | None]:
    if val is None:
        return [None] * m
    if isinstance(val, np.ndarray):
        arr = np.asarray(val, dtype=float)
        if arr.ndim == 1:
            if arr.size != n_comp:
                raise ValueError(f"c0 has {arr.size} entries, expected {n_comp}")
            return [arr.copy() for _ in range(m)]
        if arr.ndim == 2:
            if arr.shape != (m, n_comp):
                raise ValueError(f"c0 shape {arr.shape} does not match ({m}, {n_comp})")
            return [arr[i].copy() for i in range(m)]
        raise ValueError(f"c0 array must be 1D or 2D, got {arr.ndim}D")
    seq = list(val)
    if not seq:
        raise ValueError("c0 cannot be empty")
    if isinstance(seq[0], (list, tuple, np.ndarray)):
        if len(seq) != m:
            raise ValueError(f"per-dataset c0 has {len(seq)} entries, expected {m}")
        out: list[np.ndarray | None] = []
        for item in seq:
            a = np.atleast_1d(np.asarray(item, dtype=float)).ravel()
            if a.size != n_comp:
                raise ValueError(f"each c0 vector must have {n_comp} entries, got {a.size}")
            out.append(a)
        return out
    a = np.atleast_1d(np.asarray(seq, dtype=float)).ravel()
    if a.size != n_comp:
        raise ValueError(f"c0 has {a.size} entries, expected {n_comp}")
    return [a.copy() for _ in range(m)]


def _broadcast_spectra(val: Any, m: int, name: str) -> list[Any]:
    if val is None:
        return [None] * m
    if isinstance(val, np.ndarray):
        arr = np.asarray(val, dtype=float)
        if arr.ndim == 1:
            return [arr] * m
        if len(arr) == m:
            return [arr[i] for i in range(m)]
        raise ValueError(f"{name} length {len(arr)} does not match {m} datasets")
    if isinstance(val, (list, tuple)):
        if len(val) == m and any(x is None or np.ndim(x) >= 1 for x in val):
            return list(val)
        return [np.asarray(val, dtype=float)] * m
    raise ValueError(f"invalid {name}: {val!r}")


def _parse_mode_flags(
    val: bool | str | Sequence[bool],
    m: int,
    name: str,
) -> tuple[str, list[bool]]:
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok == "shared":
            return "shared", [True] * m
        if tok in ("per_dataset", "per-dataset", "independent"):
            return "per_dataset", [True] * m
        if tok in ("fixed", "none", "false"):
            return "fixed", [False] * m
        raise ValueError(f"unknown {name} mode {val!r}; expected bool, 'shared', or 'per_dataset'")
    if isinstance(val, (bool, np.bool_)):
        if bool(val):
            return "per_dataset", [True] * m
        return "fixed", [False] * m
    seq = [bool(x) for x in val]
    if len(seq) != m:
        raise ValueError(f"{name} mask has {len(seq)} entries, expected {m}")
    mode = "per_dataset" if any(seq) else "fixed"
    return mode, seq


def _raw_problem_from_tuple(
    data: Any,
    *,
    t: np.ndarray | None,
    probe: np.ndarray | None,
    sigma: np.ndarray | None,
    detector: int,
    delay_range,
    probe_range,
    t_min: float | None,
    need_noise: bool,
) -> ProblemData:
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
        raise ValueError("plain-array input needs the delay axis t")

    D = np.atleast_2d(np.asarray(data, dtype=float))
    t_arr = np.atleast_1d(np.asarray(t, dtype=float)).ravel()
    if D.shape[0] != t_arr.size:
        raise ValueError(f"data delays ({D.shape[0]}) do not match len(t) ({t_arr.size})")

    p_arr = (
        np.atleast_1d(np.asarray(probe, dtype=float)).ravel()
        if probe is not None
        else np.arange(D.shape[1], dtype=float)
    )
    if p_arr.size != D.shape[1]:
        raise ValueError(f"probe length ({p_arr.size}) does not match data pixels ({D.shape[1]})")

    sig_arr = None
    if sigma is not None:
        sig_arr = np.atleast_2d(np.asarray(sigma, dtype=float))
        if sig_arr.shape != D.shape:
            raise ValueError(f"sigma shape {sig_arr.shape} does not match data shape {D.shape}")
    elif need_noise:
        raise ValueError(
            "this array dataset carries no per-point sigma, so use_weights=True is not possible"
        )

    keep_t = np.ones(t_arr.size, dtype=bool)
    eff_delay_range = delay_range
    if eff_delay_range is None:
        from ..settings import get_settings

        eff_delay_range = get_settings().time_limits
    if eff_delay_range is not None:
        t_lo = float(np.nanmin(t_arr)) if eff_delay_range[0] is None else float(eff_delay_range[0])
        t_hi = float(np.nanmax(t_arr)) if eff_delay_range[1] is None else float(eff_delay_range[1])
        keep_t &= (t_arr >= t_lo) & (t_arr <= t_hi)
    if t_min is not None:
        keep_t &= t_arr >= float(t_min)

    keep_p = np.ones(p_arr.size, dtype=bool)
    if probe_range is not None:
        lo, hi = sorted((float(probe_range[0]), float(probe_range[1])))
        keep_p &= (p_arr >= lo) & (p_arr <= hi)

    if not np.any(keep_t) or not np.any(keep_p):
        raise ValueError("the requested delay/probe window contains no data")

    t_sub = t_arr[keep_t]
    p_sub = p_arr[keep_p]
    D_sub = D[np.ix_(keep_t, keep_p)]
    sig_sub = sig_arr[np.ix_(keep_t, keep_p)] if sig_arr is not None else None
    return ProblemData(
        t=t_sub,
        D=D_sub,
        sigma=sig_sub,
        probe=p_sub,
        detector=int(detector),
        delay_range=(float(t_sub.min()), float(t_sub.max())),
        probe_range=(float(p_sub.min()), float(p_sub.max())),
        t_min=None if t_min is None else float(t_min),
        noise_source="array_sigma" if sig_sub is not None else None,
        meta={"n_detectors": 1},
    )


def _expand_inputs(
    datasets,
    *,
    detectors,
    delay_range,
    probe_range,
    t_min,
    labels,
    c0,
    t0,
    irf_fwhm,
    coherent_artifact,
    etas,
    ground_state,
    em_spectrum,
    gs_scale,
    n_components: int,
) -> tuple[list[JointDatasetSpec], bool, list[int]]:
    """Normalise single multi-detector ``Dataset1D`` or sequence of datasets into specs."""
    expanded_single = False
    single_detectors: list[int] = []
    raw_specs: list[JointDatasetSpec] = []

    if is_dataset(datasets):
        Z = np.asarray(datasets.Z)
        n_det = Z.shape[2] if Z.ndim == 3 else 1
        if detectors is None or detectors == "all":
            det_list = list(range(n_det))
        elif isinstance(detectors, (int, np.integer)):
            det_list = [int(detectors)]
        else:
            det_list = [int(d) for d in detectors]
        if len(det_list) < 1:
            raise ValueError("at least one detector channel is required")
        expanded_single = True
        single_detectors = list(det_list)
        src_name = Path_stem_or_none(getattr(datasets, "source", None))
        for d_idx in det_list:
            lbl = f"{src_name or 'detector'}_det{d_idx}" if len(det_list) > 1 else (src_name or "dataset_1")
            raw_specs.append(JointDatasetSpec(data=datasets, detector=d_idx, label=lbl))
    else:
        items = list(datasets)
        if not items:
            raise ValueError("datasets cannot be empty")
        det_per_item = (
            [int(detectors)] * len(items)
            if isinstance(detectors, (int, np.integer))
            else (
                list(detectors)
                if isinstance(detectors, (list, tuple))
                else [detectors] * len(items)
            )
        )
        if len(det_per_item) != len(items):
            raise ValueError(f"detectors has {len(det_per_item)} entries, expected {len(items)}")

        for idx, (item, det_choice) in enumerate(zip(items, det_per_item, strict=True)):
            if isinstance(item, JointDatasetSpec):
                raw_specs.append(item)
            elif is_dataset(item):
                Z = np.asarray(item.Z)
                n_det = Z.shape[2] if Z.ndim == 3 else 1
                if det_choice == "all":
                    for d_idx in range(n_det):
                        raw_specs.append(
                            JointDatasetSpec(
                                data=item,
                                detector=d_idx,
                                label=f"dataset_{idx + 1}_det{d_idx}",
                            )
                        )
                else:
                    d_idx = 0 if det_choice is None else int(det_choice)
                    raw_specs.append(JointDatasetSpec(data=item, detector=d_idx))
            elif isinstance(item, tuple):
                if len(item) == 2:
                    raw_specs.append(JointDatasetSpec(data=item[0], t=item[1]))
                elif len(item) == 3:
                    raw_specs.append(JointDatasetSpec(data=item[0], t=item[1], probe=item[2]))
                elif len(item) == 4:
                    raw_specs.append(
                        JointDatasetSpec(data=item[0], t=item[1], probe=item[2], sigma=item[3])
                    )
                else:
                    raise ValueError(
                        f"tuple dataset item {idx} must be (D, t[, probe[, sigma]]), got length {len(item)}"
                    )
            else:
                raise TypeError(
                    f"Unsupported dataset entry {idx} of type {type(item).__name__}; "
                    "expected Dataset1D, JointDatasetSpec, or (D, t[, probe[, sigma]])"
                )

    m = len(raw_specs)
    dr_list = _broadcast_ranges(delay_range, m, "delay_range")
    pr_list = _broadcast_ranges(probe_range, m, "probe_range")
    tmin_list = _broadcast_scalar_or_seq(t_min, m, "t_min")
    lbl_list = _broadcast_scalar_or_seq(labels, m, "labels")
    c0_list = _broadcast_c0(c0, m, n_components)
    t0_list = _broadcast_scalar_or_seq(t0, m, "t0")
    irf_list = _broadcast_scalar_or_seq(irf_fwhm, m, "irf_fwhm")
    ca_list = _broadcast_scalar_or_seq(coherent_artifact, m, "coherent_artifact")
    eta_list = _broadcast_scalar_or_seq(etas, m, "etas")
    gs_list = _broadcast_spectra(ground_state, m, "ground_state")
    em_list = _broadcast_spectra(em_spectrum, m, "em_spectrum")
    gs_sc_list = _broadcast_scalar_or_seq(gs_scale, m, "gs_scale")

    merged: list[JointDatasetSpec] = []
    for i, sp in enumerate(raw_specs):
        lbl = sp.label or lbl_list[i]
        if not lbl:
            src = getattr(sp.data, "source", None)
            stem = Path_stem_or_none(src)
            lbl = stem if stem else f"dataset_{i + 1}"
            if m > 1 and sum(1 for x in raw_specs if Path_stem_or_none(getattr(x.data, "source", None)) == stem and stem) > 1:
                lbl = f"{lbl}_{i + 1}"
        merged.append(
            JointDatasetSpec(
                data=sp.data,
                t=sp.t,
                probe=sp.probe,
                sigma=sp.sigma,
                label=str(lbl),
                detector=int(sp.detector),
                delay_range=sp.delay_range if sp.delay_range is not None else dr_list[i],
                probe_range=sp.probe_range if sp.probe_range is not None else pr_list[i],
                t_min=sp.t_min if sp.t_min is not None else tmin_list[i],
                c0=sp.c0 if sp.c0 is not None else c0_list[i],
                t0=float(sp.t0) if sp.t0 is not None else float(t0_list[i]),
                irf_fwhm=sp.irf_fwhm if sp.irf_fwhm is not None else irf_list[i],
                coherent_artifact=(
                    bool(sp.coherent_artifact)
                    if sp.coherent_artifact is not None
                    else bool(ca_list[i])
                ),
                eta=sp.eta if sp.eta is not None else eta_list[i],
                weight_scale=float(sp.weight_scale),
                ground_state=sp.ground_state if sp.ground_state is not None else gs_list[i],
                em_spectrum=sp.em_spectrum if sp.em_spectrum is not None else em_list[i],
                gs_scale=sp.gs_scale if sp.gs_scale is not None else gs_sc_list[i],
                fixed_spectra=sp.fixed_spectra,
                zero_windows=sp.zero_windows,
                sign_mask=sp.sign_mask,
            )
        )
    return merged, expanded_single, single_detectors


def Path_stem_or_none(source: Any) -> str | None:
    if not source:
        return None
    from pathlib import Path

    stem = Path(str(source)).stem
    return stem or None


def _align_time_units(
    problems: list[ProblemData],
    t0s: list[float],
    irfs: list[float | None],
    labels: list[str],
    align_time_units: bool,
) -> tuple[str | None, list[float]]:
    """Ensure all datasets share a common time unit (scaling delays, t0, irf if SI units differ)."""
    raw_units = [p.time_unit for p in problems]
    ref_raw = next((u for u in raw_units if u), None)
    ref_norm = _normalise_time_unit(ref_raw)
    factors = [1.0] * len(problems)

    for idx, prob in enumerate(problems):
        u_raw = prob.time_unit
        if not u_raw or not ref_raw:
            continue
        u_norm = _normalise_time_unit(u_raw)
        if u_norm == ref_norm:
            continue
        if not align_time_units:
            raise ValueError(
                f"Dataset {idx + 1} ({labels[idx]!r}) uses time unit {u_raw!r}, differing from "
                f"{ref_raw!r}; pass align_time_units=True to convert automatically."
            )
        if u_norm not in _SI_TIME_SECONDS or ref_norm not in _SI_TIME_SECONDS:
            raise ValueError(
                f"Cannot convert unknown time unit {u_raw!r} to {ref_raw!r} on dataset "
                f"{idx + 1} ({labels[idx]!r})."
            )
        factor = _SI_TIME_SECONDS[u_norm] / _SI_TIME_SECONDS[ref_norm]
        factors[idx] = factor
        prob.t = prob.t * factor
        if prob.delay_range is not None:
            prob.delay_range = (prob.delay_range[0] * factor, prob.delay_range[1] * factor)
        if prob.t_min is not None:
            prob.t_min = prob.t_min * factor
        t0s[idx] = float(t0s[idx]) * factor
        if irfs[idx] is not None:
            irfs[idx] = float(irfs[idx]) * factor
        prob.time_unit = ref_raw
        prob.meta["orig_time_unit"] = u_raw
        prob.meta["time_scale_factor"] = factor
        logger.info(
            "Dataset %d (%r): converted time axis from %s to %s (x %.4g).",
            idx + 1,
            labels[idx],
            u_raw,
            ref_raw,
            factor,
        )
    return ref_raw, factors


def _align_probes_mode_b(
    problems: list[ProblemData],
    labels: list[str],
    align_probes: str,
) -> np.ndarray:
    """Validate or interpolate probe grids onto a common axis for shared-spectra fits."""
    mode = str(align_probes).strip().lower()
    if mode not in ("strict", "interpolate"):
        raise ValueError(f"align_probes must be 'strict' or 'interpolate', got {align_probes!r}")

    unit_entries = [
        (idx, labels[idx], p.probe_unit, _normalise_probe_unit(p.probe_unit))
        for idx, p in enumerate(problems)
        if _normalise_probe_unit(p.probe_unit)
    ]
    distinct_units = {norm for _, _, _, norm in unit_entries}
    if len(distinct_units) > 1:
        desc = ", ".join(f"{lbl} ({raw!r})" for _, lbl, raw, _ in unit_entries)
        raise ValueError(
            f"Shared spectra (spectra_mode='shared') requires matching probe units across datasets ({desc}); "
            "use spectra_mode='independent' when combining datasets with different probe units."
        )

    p0 = np.asarray(problems[0].probe, dtype=float).ravel()
    all_match = all(
        np.asarray(pr.probe).size == p0.size
        and np.allclose(np.asarray(pr.probe, dtype=float), p0, rtol=0.0, atol=1e-6)
        for pr in problems[1:]
    )
    if all_match:
        return p0.copy()

    if mode == "strict":
        raise ValueError(
            "Shared spectra (spectra_mode='shared') requires identical probe grids across datasets; "
            "use spectra_mode='independent' for datasets with different probe axes, "
            "or pass align_probes='interpolate' to interpolate onto their overlapping probe range."
        )

    lo = max(float(np.nanmin(pr.probe)) for pr in problems)
    hi = min(float(np.nanmax(pr.probe)) for pr in problems)
    if not (lo < hi):
        raise ValueError(
            "Datasets share no overlapping probe range for align_probes='interpolate'; "
            "use spectra_mode='independent'."
        )
    mask0 = (p0 >= lo - 1e-9) & (p0 <= hi + 1e-9)
    common_probe = p0[mask0]
    if common_probe.size < 2:
        raise ValueError("Fewer than 2 common probe points in overlap; use spectra_mode='independent'.")

    for idx, prob in enumerate(problems):
        p_src = np.asarray(prob.probe, dtype=float).ravel()
        if p_src.size == common_probe.size and np.allclose(p_src, common_probe, rtol=0.0, atol=1e-6):
            continue
        order = np.argsort(p_src)
        px = p_src[order]
        D_ord = prob.D[:, order]
        D_new = np.empty((D_ord.shape[0], common_probe.size), dtype=float)
        for row in range(D_ord.shape[0]):
            D_new[row] = np.interp(common_probe, px, D_ord[row])
        prob.D = D_new

        if prob.sigma is not None:
            S_ord = prob.sigma[:, order]
            idx_hi = np.clip(np.searchsorted(px, common_probe, side="right"), 1, px.size - 1)
            idx_lo = idx_hi - 1
            denom = np.where(px[idx_hi] != px[idx_lo], px[idx_hi] - px[idx_lo], 1.0)
            frac = np.clip((common_probe - px[idx_lo]) / denom, 0.0, 1.0)
            S_new = np.empty((S_ord.shape[0], common_probe.size), dtype=float)
            for row in range(S_ord.shape[0]):
                v0 = S_ord[row, idx_lo] ** 2
                v1 = S_ord[row, idx_hi] ** 2
                S_new[row] = np.sqrt(((1.0 - frac) ** 2) * v0 + (frac**2) * v1)
            prob.sigma = S_new

        prob.probe = common_probe.copy()
        prob.probe_range = (float(common_probe.min()), float(common_probe.max()))
        logger.info(
            "Dataset %d (%r): interpolated probe axis onto common overlap (%d pixels, [%.4g, %.4g]).",
            idx + 1,
            labels[idx],
            common_probe.size,
            common_probe.min(),
            common_probe.max(),
        )
    return common_probe.copy()


def _temporal_mad_sigma(M_pre: np.ndarray) -> float | None:
    """Median-across-pixels temporal MAD after subtracting each pixel's baseline offset."""
    if M_pre.ndim != 2 or M_pre.shape[0] < 4:
        return None
    centered = M_pre - np.nanmean(M_pre, axis=0, keepdims=True)
    scale_dof = np.sqrt(M_pre.shape[0] / max(M_pre.shape[0] - 1, 1))
    med = np.nanmedian(centered, axis=0)
    per_pix = 1.4826 * np.nanmedian(np.abs(centered - med[None, :]), axis=0) * scale_dof
    valid = np.isfinite(per_pix) & (per_pix > 0)
    if not np.any(valid):
        return None
    return float(np.nanmedian(per_pix[valid]))


def _estimate_dataset_noise(
    spec: JointDatasetSpec,
    prob: ProblemData,
    t0_d: float,
    irf_d: float | None,
    *,
    time_scale_factor: float = 1.0,
) -> float:
    """Estimate robust white-noise floor for balancing unweighted datasets.

    Uses per-pixel temporal MAD on pre-IRF delays when clean negative delays are
    present, falling back to Gavish-Donoho singular-value estimation on the clean
    fitted matrix (immune to pFID artefacts clipped out via ``t_min``).
    """
    from .maxent import estimate_noise

    D_clean = np.nan_to_num(prob.D, nan=0.0)
    svd_sig = float(estimate_noise(D_clean, t=None))

    irf_val = float(irf_d) if (irf_d is not None and irf_d > 0) else 0.0
    pre_cutoff = float(t0_d) - 2.0 * irf_val
    was_clipped = spec.t_min is not None and float(spec.t_min) * time_scale_factor > float(t0_d)

    mad_sig: float | None = None
    safe_pre = prob.t < pre_cutoff
    if int(np.count_nonzero(safe_pre)) >= 4:
        mad_sig = _temporal_mad_sigma(prob.D[safe_pre, :])
    elif not was_clipped and is_dataset(spec.data):
        raw_t = np.asarray(spec.data.delays, dtype=float).ravel() * time_scale_factor
        raw_pre = raw_t < pre_cutoff
        if int(np.count_nonzero(raw_pre)) >= 4:
            Z = np.asarray(spec.data.Z, dtype=float)
            if Z.ndim == 2:
                Z = Z[:, :, None]
            M_raw = Z[raw_pre, :, int(spec.detector)]
            if prob.probe_range is not None:
                p_all = np.asarray(spec.data.probe, dtype=float).ravel()
                lo, hi = sorted(prob.probe_range)
                kp = (p_all >= lo - 1e-9) & (p_all <= hi + 1e-9)
                if np.any(kp):
                    M_raw = M_raw[:, kp]
            mad_sig = _temporal_mad_sigma(M_raw)

    if mad_sig is not None and np.isfinite(mad_sig) and mad_sig > 0:
        if svd_sig > 0 and mad_sig > 5.0 * svd_sig and was_clipped:
            return svd_sig
        return mad_sig
    return svd_sig


def _resolve_joint_bounds(
    bounds: Any,
    param_names: list[str],
    n_lt: int,
    lo_def: np.ndarray,
    hi_def: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if bounds is None:
        return lo_def.copy(), hi_def.copy()
    if isinstance(bounds, dict):
        lo = lo_def.copy()
        hi = hi_def.copy()
        name_to_idx = {name: i for i, name in enumerate(param_names)}
        for k, pair in bounds.items():
            if k not in name_to_idx:
                raise ValueError(
                    f"Unknown parameter {k!r} in bounds; available parameters: {param_names}"
                )
            b_lo, b_hi = pair
            idx = name_to_idx[k]
            lo[idx] = float(b_lo)
            hi[idx] = float(b_hi)
        return lo, hi
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        b0 = np.atleast_1d(np.asarray(bounds[0], dtype=float)).ravel()
        b1 = np.atleast_1d(np.asarray(bounds[1], dtype=float)).ravel()
        if b0.size != b1.size:
            raise ValueError(f"bounds lower ({b0.size}) and upper ({b1.size}) lengths differ")
        if b0.size == len(param_names):
            return b0.copy(), b1.copy()
        if b0.size == n_lt:
            lo = lo_def.copy()
            hi = hi_def.copy()
            lo[:n_lt] = b0
            hi[:n_lt] = b1
            return lo, hi
        raise ValueError(
            f"bounds vector length {b0.size} does not match n_lifetimes ({n_lt}) "
            f"or n_params ({len(param_names)})"
        )
    raise ValueError(f"Invalid bounds specification: {bounds!r}")


def _resolve_joint_fixed(
    fixed: Any,
    param_names: list[str],
    n_lt: int,
    default_fixed: np.ndarray,
    eta_slice: slice | None,
) -> np.ndarray:
    mask = default_fixed.copy()
    if fixed is None:
        return mask
    arr = np.asarray(fixed)
    if arr.dtype.kind in "US":
        name_set = set(param_names)
        req = [str(x) for x in np.atleast_1d(arr).tolist()]
        unknown = set(req) - name_set
        if unknown:
            raise ValueError(
                f"Unknown parameter name(s) in fixed: {sorted(unknown)}; available: {param_names}"
            )
        for idx, name in enumerate(param_names):
            if name in req:
                mask[idx] = True
        return mask

    bmask = arr.astype(bool).ravel()
    if bmask.size == n_lt:
        mask[:n_lt] = bmask
        return mask
    if bmask.size == len(param_names):
        if eta_slice is not None and not np.any(bmask[eta_slice]):
            # Honour explicit full-vector mask; gauge check downstream validates it.
            pass
        return bmask
    raise ValueError(
        f"fixed mask has {bmask.size} entries, expected {n_lt} (lifetimes) or {len(param_names)} (all params)"
    )


def _scale_solve_varpro(
    C: np.ndarray,
    D: np.ndarray,
    w: np.ndarray | None,
    *,
    sign_mask=None,
    gsb_constraint=None,
    warn_rank_deficient: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``D ~ C @ S.T`` with column-norm equilibration for unconstrained VarPro."""
    from . import varpro

    if gsb_constraint is not None:
        from .constrained import solve_amplitudes_gsb_constrained

        S, R, _ = solve_amplitudes_gsb_constrained(
            C, D, gsb_constraint, weights=w, sign_mask=sign_mask
        )
        return S, R

    if sign_mask is not None:
        from .constrained import solve_amplitudes_constrained

        mask_arr = np.asarray(sign_mask, dtype=int).ravel()
        if mask_arr.size < C.shape[1]:
            mask_arr = np.concatenate([mask_arr, np.zeros(C.shape[1] - mask_arr.size, dtype=int)])
        S = solve_amplitudes_constrained(C, D, weights=w, sign_mask=mask_arr)
        return S, D - C @ S.T

    col_norms = np.linalg.norm(C, axis=0)
    active = col_norms > 1e-15
    if not np.any(active):
        return np.zeros((D.shape[1], C.shape[1]), dtype=float), D.copy()
    if np.all(active):
        S_sc, _ = varpro.project(
            C / col_norms[None, :], D, w, warn_rank_deficient=warn_rank_deficient
        )
        S = S_sc / col_norms[None, :]
        return S, D - C @ S.T

    S_act, _ = varpro.project(
        C[:, active] / col_norms[active][None, :],
        D,
        w,
        warn_rank_deficient=warn_rank_deficient,
    )
    S = np.zeros((D.shape[1], C.shape[1]), dtype=float)
    S[:, active] = S_act / col_norms[active][None, :]
    return S, D - C @ S.T


def _align_ref_spectrum_to_problem(spec_arr: Any, raw_data: Any, target_probe: np.ndarray) -> np.ndarray | None:
    if spec_arr is None:
        return None
    arr = np.asarray(spec_arr, dtype=float).ravel()
    tp = np.asarray(target_probe, dtype=float).ravel()
    if arr.size == tp.size:
        return arr
    if is_dataset(raw_data) and getattr(raw_data, "probe", None) is not None:
        full_p = np.asarray(raw_data.probe, dtype=float).ravel()
        if full_p.size == arr.size:
            order = np.argsort(full_p)
            return np.interp(tp, full_p[order], arr[order], left=0.0, right=0.0)
    raise ValueError(
        f"Reference spectrum length ({arr.size}) does not match target probe length ({tp.size})"
    )


def _solve_joint_core(
    *,
    datasets,
    model_type,
    n_components: int | None = None,
    scheme=None,
    taus=None,
    spectra_mode: Literal["independent", "shared"] = "independent",
    detectors=None,
    c0=None,
    etas=None,
    eta_fixed=None,
    fit_t0=False,
    fit_irf=False,
    t0=0.0,
    irf_fwhm=None,
    coherent_artifact=False,
    use_weights: bool | None = None,
    balance: Literal["auto", "rms", "none"] = "auto",
    equalize_dataset_weights: bool = True,
    dataset_weights=None,
    delay_range=None,
    probe_range=None,
    t_min=None,
    align_time_units: bool = True,
    align_probes: Literal["strict", "interpolate"] = "strict",
    labels=None,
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
    fixed=None,
    bounds=None,
    preview: bool = False,
    dead_population_tol: float = 1e-2,
    **driver_kwargs,
):
    from scipy.optimize import least_squares

    from ..helpers import parse_lifetime
    from ..models import get_scheme, make_model
    from ..models.propagator import concentrations, eigen_decomposition
    from ..settings import ModelType, get_settings

    s = get_settings()
    if use_weights is None:
        use_weights = bool(s.use_noise_weights)

    mode_spec = str(spectra_mode).strip().lower()
    if mode_spec not in ("independent", "shared"):
        raise ValueError(f"spectra_mode must be 'independent' or 'shared', got {spectra_mode!r}")

    mt = ModelType(str(s.model_type if model_type is None else model_type))
    scheme_obj = None
    if mt is ModelType.TARGET:
        if scheme is None:
            raise ValueError("a target model requires scheme=...")
        scheme_obj = get_scheme(scheme) if isinstance(scheme, str) else scheme
        n_comp_eff = int(scheme_obj.n_species)
    else:
        if taus is not None:
            n_comp_eff = len(list(taus))
        else:
            n_comp_eff = int(s.n_components if n_components is None else n_components)

    # Expand and normalize inputs
    specs, expanded_single, single_dets = _expand_inputs(
        datasets,
        detectors=detectors,
        delay_range=delay_range,
        probe_range=probe_range,
        t_min=t_min,
        labels=labels,
        c0=c0,
        t0=t0,
        irf_fwhm=irf_fwhm,
        coherent_artifact=coherent_artifact,
        etas=etas,
        ground_state=ground_state,
        em_spectrum=em_spectrum,
        gs_scale=gs_scale,
        n_components=n_comp_eff,
    )
    m_ds = len(specs)
    ds_labels = [str(sp.label) for sp in specs]

    # Parse dataset weights multiplier override if given
    if dataset_weights is not None:
        dw_override = np.atleast_1d(np.asarray(dataset_weights, dtype=float)).ravel()
        if dw_override.size != m_ds:
            raise ValueError(f"dataset_weights has {dw_override.size} entries, expected {m_ds}")
        if np.any(dw_override <= 0) or not np.all(np.isfinite(dw_override)):
            raise ValueError("dataset_weights must be finite and strictly positive")
    else:
        dw_override = np.array([sp.weight_scale for sp in specs], dtype=float)

    # Prepare ProblemData per dataset
    problems: list[ProblemData] = [
        _raw_problem_from_tuple(
            sp.data,
            t=sp.t,
            probe=sp.probe,
            sigma=sp.sigma,
            detector=sp.detector,
            delay_range=sp.delay_range,
            probe_range=sp.probe_range,
            t_min=sp.t_min,
            need_noise=bool(use_weights),
        )
        for sp in specs
    ]

    t0s_in = [float(sp.t0 or 0.0) for sp in specs]
    irfs_in = [None if sp.irf_fwhm is None else float(sp.irf_fwhm) for sp in specs]
    cas_in = [bool(sp.coherent_artifact) for sp in specs]

    # Align SI time units
    _, time_factors = _align_time_units(problems, t0s_in, irfs_in, ds_labels, align_time_units)

    # Align probes when spectra are shared across datasets
    shared_probe = _align_probes_mode_b(problems, ds_labels, align_probes) if mode_spec == "shared" else None

    # Base model for rate matrix & initial guesses
    base_model = make_model(
        mt,
        n_comp_eff,
        scheme=scheme_obj,
        fit_t0=False,
        fit_irf=False,
        t0=t0s_in[0],
        irf_fwhm=irfs_in[0],
        coherent_artifact=False,
    )
    n_lt = int(base_model.n_lifetimes)

    # Parse lifetimes guess
    if taus is not None:
        taus_parsed = np.array(
            [parse_lifetime(v, field=f"tau{i + 1}") for i, v in enumerate(taus)],
            dtype=float,
        )
        if taus_parsed.size != n_lt:
            raise ValueError(f"expected {n_lt} lifetime(s), got {taus_parsed.size}")
    else:
        t_all = np.concatenate([p.t for p in problems])
        taus_parsed = base_model.initial_guess(t_all)[:n_lt]

    # Resolve c0 per dataset
    default_vec = np.asarray(base_model.c0, dtype=float)
    has_custom_c0 = any(sp.c0 is not None for sp in specs)
    c0_list = [
        (np.asarray(sp.c0, dtype=float).ravel() if sp.c0 is not None else default_vec.copy())
        for sp in specs
    ]
    for idx, c0v in enumerate(c0_list):
        if c0v.size != n_comp_eff:
            raise ValueError(f"dataset {idx + 1} c0 has {c0v.size} entries, expected {n_comp_eff}")

    # Parse t0 / irf fitting modes + rising-edge auto-guard for early-clipped datasets
    t0_mode, fit_t0_flags = _parse_mode_flags(fit_t0, m_ds, "fit_t0")
    irf_mode, fit_irf_flags = _parse_mode_flags(fit_irf, m_ds, "fit_irf")

    if not preview:
        for d in range(m_ds):
            t_min_d = float(np.min(problems[d].t))
            eff_irf = float(irfs_in[d]) if (irfs_in[d] is not None and irfs_in[d] > 0) else 0.0
            no_edge = (t_min_d > t0s_in[d] + 0.5 * eff_irf) and (
                int(np.count_nonzero(problems[d].t <= t0s_in[d])) == 0
            )
            if not no_edge:
                continue
            if t0_mode == "per_dataset" and fit_t0_flags[d]:
                fit_t0_flags[d] = False
                logger.warning(
                    "Dataset %d (%r): fitted delays start at %.4g (past t0 = %.4g; no rising edge) "
                    "-- holding t0 fixed.",
                    d + 1,
                    ds_labels[d],
                    t_min_d,
                    t0s_in[d],
                )
            if irf_mode == "per_dataset" and fit_irf_flags[d]:
                fit_irf_flags[d] = False
                logger.warning(
                    "Dataset %d (%r): fitted delays start past rising edge -- holding IRF FWHM fixed.",
                    d + 1,
                    ds_labels[d],
                )
            if cas_in[d]:
                cas_in[d] = False
                logger.warning(
                    "Dataset %d (%r): coherent artefact disabled because fitted delays exclude time zero.",
                    d + 1,
                    ds_labels[d],
                )

    if t0_mode == "per_dataset" and not any(fit_t0_flags):
        t0_mode = "fixed"
    if irf_mode == "per_dataset" and not any(fit_irf_flags):
        irf_mode = "fixed"

    # Build base Weights & noise/equalization scaling per dataset
    bal_req = str(balance).strip().lower()
    if bal_req not in ("auto", "rms", "none"):
        raise ValueError(f"balance must be 'auto', 'rms', or 'none', got {balance!r}")

    base_weights: list[Weights] = [
        build_weights(
            prob.D,
            prob.sigma,
            use_weights=bool(use_weights),
            source=prob.noise_source,
        )
        for prob in problems
    ]
    n_pts_each = [bw.n_points for bw in base_weights]
    mean_pts = float(np.mean(n_pts_each)) if n_pts_each else 1.0
    alpha_eq = (
        np.array([np.sqrt(mean_pts / max(n_p, 1)) for n_p in n_pts_each], dtype=float)
        if (equalize_dataset_weights and m_ds > 1)
        else np.ones(m_ds, dtype=float)
    )

    rms_each = np.array(
        [
            float(np.sqrt(np.mean(prob.D[bw.mask] ** 2))) if np.any(bw.mask) else 1.0
            for prob, bw in zip(problems, base_weights, strict=True)
        ],
        dtype=float,
    )

    est_sigmas: np.ndarray | None = None
    w_noise = np.ones(m_ds, dtype=float)
    if use_weights:
        eff_balance_mode = "experimental_weights"
        opt_weights: list[np.ndarray | None] = [
            (alpha_eq[d] * dw_override[d]) * base_weights[d].w for d in range(m_ds)
        ]
        ds_eff_weights = alpha_eq * dw_override
    else:
        if m_ds == 1 and bal_req == "auto" and float(dw_override[0]) == 1.0:
            eff_balance_mode = "none"
        elif bal_req == "auto":
            eff_balance_mode = "auto"
            raw_sigmas = np.array(
                [
                    _estimate_dataset_noise(
                        specs[d],
                        problems[d],
                        t0s_in[d],
                        irfs_in[d],
                        time_scale_factor=time_factors[d],
                    )
                    for d in range(m_ds)
                ],
                dtype=float,
            )
            rel_thresh = 1e-6 * np.maximum(rms_each, 1e-12)
            if np.all(raw_sigmas < rel_thresh):
                est_sigmas = np.maximum(rms_each, 1e-12)
            else:
                est_sigmas = np.maximum(raw_sigmas, rel_thresh)
            w_noise = 1.0 / est_sigmas
        elif bal_req == "rms":
            eff_balance_mode = "rms"
            est_sigmas = np.maximum(rms_each, 1e-12)
            w_noise = 1.0 / est_sigmas
        else:
            eff_balance_mode = "none" if np.allclose(dw_override, 1.0) else "manual"

        ds_eff_weights = alpha_eq * dw_override * w_noise
        if m_ds == 1 and float(ds_eff_weights[0]) == 1.0:
            opt_weights = [None]
        else:
            opt_weights = [
                np.where(base_weights[d].mask, ds_eff_weights[d], 0.0) for d in range(m_ds)
            ]

    # Prepare GSB & sign constraints
    if constrain_esa_positive and mt is ModelType.PARALLEL and not allow_das:
        raise ValueError(
            "constrain_esa_positive=True applies to species spectra (Sequential/Target), not Parallel DAS."
        )

    gsb_constraints: list[Any] = [None] * m_ds
    gs_aligned_list: list[np.ndarray | None] = [None] * m_ds
    em_aligned_list: list[np.ndarray | None] = [None] * m_ds
    gs_scale_list: list[Any] = [sp.gs_scale if sp.gs_scale is not None else gs_scale for sp in specs]

    if mode_spec == "independent":
        for d in range(m_ds):
            gs_aligned_list[d] = _align_ref_spectrum_to_problem(
                specs[d].ground_state, specs[d].data, problems[d].probe
            )
            em_aligned_list[d] = _align_ref_spectrum_to_problem(
                specs[d].em_spectrum, specs[d].data, problems[d].probe
            )
            if constrain_esa_positive and not preview:
                if gs_aligned_list[d] is None:
                    raise ValueError(
                        f"constrain_esa_positive=True requires ground_state for dataset {d + 1} ({ds_labels[d]!r})"
                    )
                gsc = gs_scale_list[d]
                if gsc is None or isinstance(gsc, str) or np.ndim(gsc) != 0:
                    raise ValueError(
                        "constrain_esa_positive=True requires a numeric scalar gs_scale"
                    )
                from .constrained import GSBConstraint

                gsb_constraints[d] = GSBConstraint(
                    gs_spectrum=gs_aligned_list[d],
                    alpha=float(gsc),
                    f=gs_stoichiometry,
                    n_artifact=3 if cas_in[d] else 0,
                )
    else:
        gs_ref_in = next((sp.ground_state for sp in specs if sp.ground_state is not None), None)
        em_ref_in = next((sp.em_spectrum for sp in specs if sp.em_spectrum is not None), None)
        gs_shared_aligned = _align_ref_spectrum_to_problem(gs_ref_in, specs[0].data, shared_probe)
        em_shared_aligned = _align_ref_spectrum_to_problem(em_ref_in, specs[0].data, shared_probe)
        gs_aligned_list = [gs_shared_aligned] * m_ds
        em_aligned_list = [em_shared_aligned] * m_ds
        if constrain_esa_positive and not preview:
            if gs_shared_aligned is None:
                raise ValueError(
                    "constrain_esa_positive=True requires ground_state when spectra_mode='shared'."
                )
            gsc = gs_scale_list[0]
            if gsc is None or isinstance(gsc, str) or np.ndim(gsc) != 0:
                raise ValueError("constrain_esa_positive=True requires a numeric scalar gs_scale")
            from .constrained import GSBConstraint

            total_art = sum(3 if ca else 0 for ca in cas_in)
            gsb_constraints = [
                GSBConstraint(
                    gs_spectrum=gs_shared_aligned,
                    alpha=float(gsc),
                    f=gs_stoichiometry,
                    n_artifact=total_art,
                )
            ]

    # Resolve per-species fixed reference spectra, probe warps, zero windows & sign masks
    from .spectral_constraints import (
        ResolvedSpectralConstraints,
        build_fixed_spectra_info,
        resolve_spectral_constraints,
        solve_amplitudes_general,
    )

    species_labels_base = list(base_model.species_labels())
    shared_constraints: ResolvedSpectralConstraints | None = None
    ds_constraints: list[ResolvedSpectralConstraints] = []

    if mode_spec == "shared":
        eff_fs = (
            fixed_spectra
            if fixed_spectra is not None
            else next((sp.fixed_spectra for sp in specs if sp.fixed_spectra is not None), None)
        )
        eff_zw = (
            zero_windows
            if zero_windows is not None
            else next((sp.zero_windows for sp in specs if sp.zero_windows is not None), None)
        )
        eff_sm = (
            sign_mask
            if sign_mask is not None
            else next((sp.sign_mask for sp in specs if sp.sign_mask is not None), None)
        )
        shared_constraints = resolve_spectral_constraints(
            species_labels=species_labels_base,
            target_probe=shared_probe,
            fixed_spectra=eff_fs,
            zero_windows=eff_zw,
            sign_mask=eff_sm,
            raw_dataset=specs[0].data,
            gs_spectrum=gs_aligned_list[0],
        )
        if (
            not constrain_esa_positive
            and any(p.kind == "absorption" for p in shared_constraints.references.values())
            and gs_aligned_list[0] is not None
            and np.any(np.maximum(0.0, gs_aligned_list[0]) > 0)
        ):
            gsc = gs_scale_list[0]
            if gsc is None or isinstance(gsc, str) or np.ndim(gsc) != 0:
                raise ValueError(
                    "ReferenceSpectrumSpec(..., kind='absorption') with ground_state requires a numeric scalar gs_scale"
                )
    else:
        for d in range(m_ds):
            eff_fs_d = specs[d].fixed_spectra if specs[d].fixed_spectra is not None else fixed_spectra
            eff_zw_d = specs[d].zero_windows if specs[d].zero_windows is not None else zero_windows
            eff_sm_d = specs[d].sign_mask if specs[d].sign_mask is not None else sign_mask
            prefix_d = f"ds{d + 1}_" if m_ds > 1 else ""
            try:
                c_d = resolve_spectral_constraints(
                    species_labels=species_labels_base,
                    target_probe=problems[d].probe,
                    fixed_spectra=eff_fs_d,
                    zero_windows=eff_zw_d,
                    sign_mask=eff_sm_d,
                    raw_dataset=specs[d].data,
                    gs_spectrum=gs_aligned_list[d],
                    param_prefix=prefix_d,
                )
            except ValueError as exc:
                if specs[d].fixed_spectra is None and fixed_spectra is not None:
                    raise ValueError(
                        f"Dataset {d + 1} ({ds_labels[d]!r}): top-level fixed_spectra failed ({exc}). "
                        "Attach fixed_spectra to each JointDatasetSpec when datasets cover different probe windows."
                    ) from exc
                raise
            if (
                not constrain_esa_positive
                and any(p.kind == "absorption" for p in c_d.references.values())
                and gs_aligned_list[d] is not None
                and np.any(np.maximum(0.0, gs_aligned_list[d]) > 0)
            ):
                gsc = gs_scale_list[d]
                if gsc is None or isinstance(gsc, str) or np.ndim(gsc) != 0:
                    raise ValueError(
                        f"Dataset {d + 1} ({ds_labels[d]!r}): ReferenceSpectrumSpec(..., kind='absorption') "
                        "with ground_state requires a numeric scalar gs_scale"
                    )
            ds_constraints.append(c_d)

    # Build joint parameter vector, names, bounds, fixed mask
    param_names: list[str] = list(base_model.lifetime_names())
    p0_list: list[float] = list(taus_parsed.tolist())
    lo_list: list[float] = [1e-5] * n_lt
    hi_list: list[float] = [np.inf] * n_lt
    def_fixed_list: list[bool] = [False] * n_lt

    t_lo_all = min(float(np.nanmin(p.t)) for p in problems)
    t_hi_all = max(float(np.nanmax(p.t)) for p in problems)

    t0_indices: list[int | None] = [None] * m_ds
    if t0_mode == "shared":
        t0_idx = len(param_names)
        param_names.append("t0")
        p0_list.append(t0s_in[0])
        lo_list.append(min(t0s_in[0], 0.0, t_lo_all))
        hi_list.append(max(t0s_in[0], 0.0, t_hi_all))
        def_fixed_list.append(False)
        t0_indices = [t0_idx] * m_ds
    elif t0_mode == "per_dataset":
        for d in range(m_ds):
            if fit_t0_flags[d]:
                t0_indices[d] = len(param_names)
                param_names.append(f"t0_{d + 1}")
                p0_list.append(t0s_in[d])
                lo_d = min(t0s_in[d], 0.0, float(np.nanmin(problems[d].t)))
                hi_d = max(t0s_in[d], 0.0, float(np.nanmax(problems[d].t)))
                lo_list.append(lo_d)
                hi_list.append(hi_d)
                def_fixed_list.append(False)

    irf_indices: list[int | None] = [None] * m_ds
    if irf_mode == "shared":
        irf_idx = len(param_names)
        param_names.append("irf_fwhm")
        w0 = 0.0 if irfs_in[0] is None else float(irfs_in[0])
        p0_list.append(w0)
        lo_list.append(1e-4)
        hi_list.append(t_hi_all - t_lo_all)
        def_fixed_list.append(False)
        irf_indices = [irf_idx] * m_ds
    elif irf_mode == "per_dataset":
        for d in range(m_ds):
            if fit_irf_flags[d]:
                irf_indices[d] = len(param_names)
                param_names.append(f"irf_fwhm_{d + 1}")
                wd = 0.0 if irfs_in[d] is None else float(irfs_in[d])
                p0_list.append(wd)
                lo_list.append(1e-4)
                hi_list.append(float(np.nanmax(problems[d].t) - np.nanmin(problems[d].t)))
                def_fixed_list.append(False)

    eta_slice: slice | None = None
    eta_init_vals = np.ones(m_ds, dtype=float)
    if mode_spec == "shared":
        eta_start = len(param_names)
        if eta_fixed is not None:
            eta_fix_flags = [bool(x) for x in eta_fixed]
            if len(eta_fix_flags) != m_ds:
                raise ValueError(f"eta_fixed has {len(eta_fix_flags)} entries, expected {m_ds}")
        else:
            eta_fix_flags = [True] + [False] * (m_ds - 1)
        rms_ref = max(float(rms_each[0]), 1e-12)
        for d in range(m_ds):
            if specs[d].eta is not None:
                e0 = float(specs[d].eta)
            elif d == 0:
                e0 = 1.0
            else:
                e0 = float(np.clip(rms_each[d] / rms_ref, 1e-3, 1e3))
            if e0 <= 0 or not np.isfinite(e0):
                raise ValueError(f"eta for dataset {d + 1} must be positive and finite, got {e0!r}")
            eta_init_vals[d] = e0
            param_names.append(f"eta_{d + 1}")
            p0_list.append(e0)
            lo_list.append(1e-6)
            hi_list.append(np.inf)
            def_fixed_list.append(eta_fix_flags[d])
        eta_slice = slice(eta_start, len(param_names))

    shared_warp_slice: slice | None = None
    ds_warp_slices: list[slice | None] = [None] * m_ds
    if not preview:
        if mode_spec == "shared" and shared_constraints is not None and shared_constraints.n_warp_params > 0:
            w_start = len(param_names)
            w_lo, w_hi = shared_constraints.warp_bounds()
            param_names.extend(shared_constraints.warp_param_names())
            p0_list.extend(shared_constraints.warp_p0().tolist())
            lo_list.extend(w_lo.tolist())
            hi_list.extend(w_hi.tolist())
            def_fixed_list.extend([False] * shared_constraints.n_warp_params)
            shared_warp_slice = slice(w_start, len(param_names))
        elif mode_spec == "independent":
            for d in range(m_ds):
                c_d = ds_constraints[d]
                if c_d.n_warp_params > 0:
                    w_start = len(param_names)
                    w_lo, w_hi = c_d.warp_bounds()
                    param_names.extend(c_d.warp_param_names())
                    p0_list.extend(c_d.warp_p0().tolist())
                    lo_list.extend(w_lo.tolist())
                    hi_list.extend(w_hi.tolist())
                    def_fixed_list.extend([False] * c_d.n_warp_params)
                    ds_warp_slices[d] = slice(w_start, len(param_names))

    p_initial = np.asarray(p0_list, dtype=float)
    lo_arr = np.asarray(lo_list, dtype=float)
    hi_arr = np.asarray(hi_list, dtype=float)
    def_fixed_arr = np.asarray(def_fixed_list, dtype=bool)

    if not preview:
        lo_arr, hi_arr = _resolve_joint_bounds(bounds, param_names, n_lt, lo_arr, hi_arr)
        fixed_mask = _resolve_joint_fixed(fixed, param_names, n_lt, def_fixed_arr, eta_slice)
        p_full = p_initial.copy()
        finite_p = np.isfinite(p_full)
        if np.any(p_full[finite_p] < lo_arr[finite_p]) or np.any(p_full[finite_p] > hi_arr[finite_p]):
            raise ValueError("initial parameters lie outside bounds")

        infinite = ~np.isfinite(p_full)
        if np.any(infinite & ~fixed_mask):
            fixed_mask = fixed_mask | infinite

        if eta_slice is not None and not np.any(fixed_mask[eta_slice]):
            raise ValueError(
                "With shared spectra (spectra_mode='shared'), at least one dataset scale factor eta must be fixed "
                "(default eta_1 = 1.0) to prevent scale degeneracy."
            )

        free = ~fixed_mask
        if not np.any(free):
            raise ValueError("every parameter is fixed; there is nothing to fit")
    else:
        fixed_mask = np.ones(len(param_names), dtype=bool)
        free = np.zeros(len(param_names), dtype=bool)
        p_full = p_initial.copy()

    def _unpack_all(p_vec: np.ndarray):
        taus_u = p_vec[:n_lt]
        t0_u = [t0s_in[d] if t0_indices[d] is None else float(p_vec[t0_indices[d]]) for d in range(m_ds)]
        irf_u = [
            irfs_in[d] if irf_indices[d] is None else float(p_vec[irf_indices[d]])
            for d in range(m_ds)
        ]
        eta_u = p_vec[eta_slice].copy() if eta_slice is not None else np.ones(m_ds, dtype=float)
        sh_warp = None if shared_warp_slice is None else p_vec[shared_warp_slice].copy()
        ds_warps = [None if sl is None else p_vec[sl].copy() for sl in ds_warp_slices]
        return taus_u, t0_u, irf_u, eta_u, sh_warp, ds_warps

    # Prebuild Model instances for artifact basis helper reuse
    ds_models = [
        make_model(
            mt,
            n_comp_eff,
            scheme=scheme_obj,
            fit_t0=False,
            fit_irf=False,
            t0=t0s_in[d],
            irf_fwhm=irfs_in[d],
            coherent_artifact=cas_in[d],
        )
        for d in range(m_ds)
    ]

    if mode_spec == "shared":
        D_stack = np.vstack([p.D for p in problems])
        total_art = sum(3 if ca else 0 for ca in cas_in)
        row_slices: list[slice] = []
        cursor = 0
        for p in problems:
            n_r = p.D.shape[0]
            row_slices.append(slice(cursor, cursor + n_r))
            cursor += n_r
        if any(w is not None for w in opt_weights):
            w_blocks = [
                (
                    np.broadcast_to(opt_weights[d], problems[d].D.shape)
                    if opt_weights[d] is not None
                    else np.where(base_weights[d].mask, 1.0, 0.0)
                )
                for d in range(m_ds)
            ]
            W_stack: np.ndarray | None = np.vstack(w_blocks)
        else:
            W_stack = None

    def _evaluate(p_vec: np.ndarray, *, final: bool = False):
        taus_u, t0_u, irf_u, eta_u, sh_warp, ds_warps = _unpack_all(p_vec)
        K_mat = base_model.rate_matrix(taus_u)
        C_kin_list = [
            concentrations(
                K_mat,
                c0_list[d],
                problems[d].t,
                t0=t0_u[d],
                irf_fwhm=irf_u[d],
                check_degenerate=final,
            )
            for d in range(m_ds)
        ]
        C_art_list = [
            (
                ds_models[d].artifact_basis(problems[d].t, t0=t0_u[d], irf_fwhm=irf_u[d])
                if cas_in[d]
                else None
            )
            for d in range(m_ds)
        ]

        if mode_spec == "independent":
            S_list: list[np.ndarray] = []
            R_list: list[np.ndarray] = []
            C_full_list: list[np.ndarray] = []
            sr_list: list[Any] = []
            for d in range(m_ds):
                C_d = (
                    C_kin_list[d]
                    if C_art_list[d] is None
                    else np.hstack([C_kin_list[d], C_art_list[d]])
                )
                C_full_list.append(C_d)
                c_d = ds_constraints[d]
                if c_d.has_constraints or gsb_constraints[d] is not None or sign_mask is not None:
                    ref_vecs_d, gs_warped_d = c_d.evaluate_references(ds_warps[d])
                    gs_eff_d = gs_warped_d if gs_warped_d is not None else gs_aligned_list[d]
                    sr_d = solve_amplitudes_general(
                        C_d,
                        problems[d].D,
                        opt_weights[d],
                        constraints=c_d,
                        ref_vectors=ref_vecs_d,
                        sign_mask=c_d.sign_mask if c_d.sign_mask is not None else sign_mask,
                        gsb_constraint=gsb_constraints[d],
                        gs_spectrum=gs_eff_d,
                        gs_scale=gs_scale_list[d],
                        gs_stoichiometry=gs_stoichiometry,
                        n_kinetic=n_comp_eff,
                        warn_rank_deficient=final,
                    )
                    S_d, R_d = sr_d.S, sr_d.R
                    sr_list.append(sr_d)
                else:
                    S_d, R_d = _scale_solve_varpro(
                        C_d,
                        problems[d].D,
                        opt_weights[d],
                        sign_mask=sign_mask,
                        gsb_constraint=gsb_constraints[d],
                        warn_rank_deficient=final,
                    )
                    sr_list.append(None)
                S_list.append(S_d)
                R_list.append(R_d)
            return K_mat, taus_u, t0_u, irf_u, eta_u, C_kin_list, C_full_list, S_list, R_list, None, sr_list

        # Shared species spectra stacked solve
        n_rows_tot = D_stack.shape[0]
        C_stack = np.zeros((n_rows_tot, n_comp_eff + total_art), dtype=float)
        art_col = n_comp_eff
        art_col_slices: list[slice | None] = []
        C_full_list = []
        for d in range(m_ds):
            rs = row_slices[d]
            C_stack[rs, :n_comp_eff] = eta_u[d] * C_kin_list[d]
            if C_art_list[d] is not None:
                n_a = C_art_list[d].shape[1]
                C_stack[rs, art_col : art_col + n_a] = C_art_list[d]
                art_col_slices.append(slice(art_col, art_col + n_a))
                art_col += n_a
                C_full_list.append(np.hstack([C_kin_list[d], C_art_list[d]]))
            else:
                art_col_slices.append(None)
                C_full_list.append(C_kin_list[d])

        assert shared_constraints is not None
        if shared_constraints.has_constraints or (gsb_constraints and gsb_constraints[0] is not None) or sign_mask is not None:
            ref_vecs_sh, gs_warped_sh = shared_constraints.evaluate_references(sh_warp)
            gs_eff_sh = gs_warped_sh if gs_warped_sh is not None else gs_aligned_list[0]
            sr_shared = solve_amplitudes_general(
                C_stack,
                D_stack,
                W_stack,
                constraints=shared_constraints,
                ref_vectors=ref_vecs_sh,
                sign_mask=shared_constraints.sign_mask if shared_constraints.sign_mask is not None else sign_mask,
                gsb_constraint=gsb_constraints[0] if gsb_constraints else None,
                gs_spectrum=gs_eff_sh,
                gs_scale=gs_scale_list[0],
                gs_stoichiometry=gs_stoichiometry,
                n_kinetic=n_comp_eff,
                warn_rank_deficient=final,
            )
            S_stack, R_stack = sr_shared.S, sr_shared.R
        else:
            sr_shared = None
            S_stack, R_stack = _scale_solve_varpro(
                C_stack,
                D_stack,
                W_stack,
                sign_mask=sign_mask,
                gsb_constraint=gsb_constraints[0],
                warn_rank_deficient=final,
            )
        S_shared = S_stack[:, :n_comp_eff]
        S_list = []
        R_list = []
        for d in range(m_ds):
            rs = row_slices[d]
            if art_col_slices[d] is not None:
                S_d = np.hstack([eta_u[d] * S_shared, S_stack[:, art_col_slices[d]]])
            else:
                S_d = eta_u[d] * S_shared
            S_list.append(S_d)
            R_list.append(R_stack[rs])
        return K_mat, taus_u, t0_u, irf_u, eta_u, C_kin_list, C_full_list, S_list, R_list, S_shared, sr_shared

    def _flat_residuals(R_list: list[np.ndarray]) -> np.ndarray:
        chunks = []
        for d in range(m_ds):
            r_raw = residual_vector(R_list[d], base_weights[d])
            if not use_weights and (m_ds > 1 or float(ds_eff_weights[d]) != 1.0):
                r_raw = r_raw * float(ds_eff_weights[d])
            elif use_weights:
                r_raw = r_raw * float(ds_eff_weights[d])
            chunks.append(r_raw)
        return np.concatenate(chunks)

    # Optimize or preview
    report: FitReport | None = None
    jac_mat: np.ndarray | None = None

    if not preview:
        method = str(driver_kwargs.pop("method", "trf") or "trf")
        max_iterations = int(driver_kwargs.pop("max_iterations", s.max_iterations))
        ftol = float(driver_kwargs.pop("ftol", s.ftol))
        xtol = float(driver_kwargs.pop("xtol", s.xtol))
        x_scale = driver_kwargs.pop("x_scale", "jac")
        callback = driver_kwargs.pop("callback", None)
        if driver_kwargs:
            raise TypeError(f"Unexpected keyword argument(s): {sorted(driver_kwargs)}")

        bounded = bool(np.any(np.isfinite(lo_arr[free])) or np.any(np.isfinite(hi_arr[free])))
        if method not in _BOUNDED_METHODS and bounded:
            raise ValueError(
                f"method {method!r} cannot honour bounds; use one of {_BOUNDED_METHODS}"
            )

        n_eval = 0

        def _lsq_fun(p_free):
            nonlocal n_eval
            p_trial = p_full.copy()
            p_trial[free] = p_free
            _, _, _, _, _, _, _, _, R_list, _, _ = _evaluate(p_trial, final=False)
            vec = _flat_residuals(R_list)
            n_eval += 1
            if callback is not None:
                callback(n_eval, p_trial, 0.5 * float(np.dot(vec, vec)))
            return vec

        lsq_kw: dict[str, Any] = {
            "ftol": ftol,
            "xtol": xtol,
            "max_nfev": max_iterations,
            "method": method,
            "x_scale": x_scale,
        }
        if method in _BOUNDED_METHODS:
            lsq_kw["bounds"] = (lo_arr[free], hi_arr[free])

        sol = least_squares(_lsq_fun, p_full[free], **lsq_kw)
        p_full[free] = sol.x
        jac_mat = np.asarray(sol.jac, dtype=float) if getattr(sol, "jac", None) is not None else None
        converged = bool(sol.success) and sol.status > 0
        at_bounds = _bounds_hit(p_full, lo_arr, hi_arr, fixed_mask, param_names)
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
                "Joint fit did not converge (status %d): %s", sol.status, sol.message
            )
        if at_bounds:
            logger.warning("Parameter(s) resting on a bound: %s", ", ".join(at_bounds))

    # Final evaluation
    K_mat, taus_u, t0_u, irf_u, eta_u, C_kin_list, C_full_list, S_list, R_list, S_shared, sr_payload = _evaluate(
        p_full, final=True
    )

    # Observable species check per dataset when spectra are independent (guard clipped datasets against vanishing early states)
    observable_masks: list[np.ndarray] = []
    n_amp_list: list[int] = []
    sub_constraints_final: list[ResolvedSpectralConstraints | None] = []
    sr_final_list: list[Any] = list(sr_payload) if mode_spec == "independent" else []
    for d in range(m_ds):
        n_art_d = 3 if cas_in[d] else 0
        if mode_spec == "independent":
            c_d = ds_constraints[d]
            peak_pop = np.max(np.abs(C_kin_list[d]), axis=0)
            obs = peak_pop >= float(dead_population_tol)
            if not np.any(obs):
                obs[:] = True
            if not np.all(obs):
                dead_names = [base_model.species_labels()[i] for i in np.flatnonzero(~obs)]
                logger.warning(
                    "Dataset %d (%r): species %s unobservable in fitted window "
                    "(peak |C| < %.3g) -- zeroing those columns.",
                    d + 1,
                    ds_labels[d],
                    ", ".join(dead_names),
                    dead_population_tol,
                )
                active_cols = np.concatenate([obs, np.ones(n_art_d, dtype=bool)])
                C_act = C_full_list[d][:, active_cols]
                sub_c = c_d.subset(obs)
                warp_vec_d = None if ds_warp_slices[d] is None else p_full[ds_warp_slices[d]]
                ref_vecs_d, gs_warped_d = c_d.evaluate_references(warp_vec_d)
                old_to_new = {old: new for new, old in enumerate(np.flatnonzero(obs))}
                sub_refs = {old_to_new[k]: v for k, v in ref_vecs_d.items() if k in old_to_new}
                gs_eff_d = gs_warped_d if gs_warped_d is not None else gs_aligned_list[d]
                sr_act = solve_amplitudes_general(
                    C_act,
                    problems[d].D,
                    opt_weights[d],
                    constraints=sub_c,
                    ref_vectors=sub_refs,
                    sign_mask=sub_c.sign_mask,
                    gsb_constraint=None,
                    gs_spectrum=gs_eff_d,
                    gs_scale=gs_scale_list[d],
                    gs_stoichiometry=gs_stoichiometry,
                    n_kinetic=int(np.count_nonzero(obs)),
                    warn_rank_deficient=False,
                )
                S_new = np.zeros_like(S_list[d])
                S_new[:, active_cols] = sr_act.S
                S_list[d] = S_new
                R_list[d] = sr_act.R
                # Remap gamma back to full species indices
                new_to_old = np.flatnonzero(obs)
                sr_act.gamma = {int(new_to_old[nk]): val for nk, val in sr_act.gamma.items()}
                sr_act.gamma_err = {int(new_to_old[nk]): val for nk, val in sr_act.gamma_err.items()}
                sr_final_list[d] = sr_act
                sub_constraints_final.append(c_d)
                n_amp_list.append(int(sr_act.n_amplitudes))
            else:
                marginal = (peak_pop >= float(dead_population_tol)) & (peak_pop < 0.05)
                if np.any(marginal):
                    m_names = [base_model.species_labels()[i] for i in np.flatnonzero(marginal)]
                    logger.info(
                        "Dataset %d (%r): species %s has < 5%% peak population in fitted window "
                        "(spectral amplitudes may carry high variance).",
                        d + 1,
                        ds_labels[d],
                        ", ".join(m_names),
                    )
                sub_constraints_final.append(c_d)
                sr_d = sr_final_list[d]
                n_amp_list.append(
                    int(sr_d.n_amplitudes)
                    if sr_d is not None
                    else int(problems[d].D.shape[1] * (int(np.count_nonzero(obs)) + n_art_d))
                )
            observable_masks.append(obs)
        else:
            observable_masks.append(np.ones(n_comp_eff, dtype=bool))
            sub_constraints_final.append(shared_constraints)
            n_amp_list.append(int(problems[d].D.shape[1] * n_art_d))

    if mode_spec == "shared":
        if sr_payload is not None:
            n_amps_tot = int(sr_payload.n_amplitudes)
        else:
            n_amps_tot = int(shared_probe.size * (n_comp_eff + sum(3 if ca else 0 for ca in cas_in)))
    else:
        n_amps_tot = int(sum(n_amp_list))

    n_nl_free = int(np.count_nonzero(free))
    n_pts_tot = int(sum(n_pts_each))
    dof_tot = n_pts_tot - n_nl_free - n_amps_tot
    dof_nl_tot = n_pts_tot - n_nl_free

    # Compute conditional 1-sigma gamma uncertainties if any shape-pinned spectra are present
    sr_shared_final = sr_payload if mode_spec == "shared" else None
    if mode_spec == "shared" and shared_constraints is not None and shared_constraints.references:
        sh_warp = p_full[shared_warp_slice] if shared_warp_slice is not None else None
        ref_vecs_sh, gs_warped_sh = shared_constraints.evaluate_references(sh_warp)
        gs_eff_sh = gs_warped_sh if gs_warped_sh is not None else gs_aligned_list[0]
        C_stack_final = np.zeros((D_stack.shape[0], n_comp_eff + total_art), dtype=float)
        art_c = n_comp_eff
        for d in range(m_ds):
            rs = row_slices[d]
            C_stack_final[rs, :n_comp_eff] = eta_u[d] * C_kin_list[d]
            if C_full_list[d].shape[1] > n_comp_eff:
                c_art_d = C_full_list[d][:, n_comp_eff:]
                n_a = c_art_d.shape[1]
                C_stack_final[rs, art_c : art_c + n_a] = c_art_d
                art_c += n_a
        sr_shared_final = solve_amplitudes_general(
            C_stack_final,
            D_stack,
            W_stack,
            constraints=shared_constraints,
            ref_vectors=ref_vecs_sh,
            sign_mask=shared_constraints.sign_mask if shared_constraints.sign_mask is not None else sign_mask,
            gsb_constraint=gsb_constraints[0] if gsb_constraints else None,
            gs_spectrum=gs_eff_sh,
            gs_scale=gs_scale_list[0],
            gs_stoichiometry=gs_stoichiometry,
            n_kinetic=n_comp_eff,
            compute_cov=True,
            dof=max(dof_tot, 1),
            is_noise_weighted=bool(use_weights),
        )
    elif mode_spec == "independent":
        for d in range(m_ds):
            c_d = ds_constraints[d]
            if not c_d.references:
                continue
            obs = observable_masks[d]
            sub_nl_d = int(n_nl_free) if m_ds == 1 else int(np.count_nonzero(~fixed_mask[:n_lt]))
            dof_d = max(base_weights[d].n_points - sub_nl_d - n_amp_list[d], 1)
            warp_vec_d = None if ds_warp_slices[d] is None else p_full[ds_warp_slices[d]]
            ref_vecs_d, gs_warped_d = c_d.evaluate_references(warp_vec_d)
            gs_eff_d = gs_warped_d if gs_warped_d is not None else gs_aligned_list[d]
            if np.all(obs):
                sr_final_list[d] = solve_amplitudes_general(
                    C_full_list[d],
                    problems[d].D,
                    opt_weights[d],
                    constraints=c_d,
                    ref_vectors=ref_vecs_d,
                    sign_mask=c_d.sign_mask if c_d.sign_mask is not None else sign_mask,
                    gsb_constraint=gsb_constraints[d],
                    gs_spectrum=gs_eff_d,
                    gs_scale=gs_scale_list[d],
                    gs_stoichiometry=gs_stoichiometry,
                    n_kinetic=n_comp_eff,
                    compute_cov=True,
                    dof=dof_d,
                    is_noise_weighted=bool(use_weights),
                )
            else:
                n_art_d = 3 if cas_in[d] else 0
                active_cols = np.concatenate([obs, np.ones(n_art_d, dtype=bool)])
                sub_c = c_d.subset(obs)
                old_to_new = {old: new for new, old in enumerate(np.flatnonzero(obs))}
                sub_refs = {old_to_new[k]: v for k, v in ref_vecs_d.items() if k in old_to_new}
                sr_cov = solve_amplitudes_general(
                    C_full_list[d][:, active_cols],
                    problems[d].D,
                    opt_weights[d],
                    constraints=sub_c,
                    ref_vectors=sub_refs,
                    sign_mask=sub_c.sign_mask,
                    gsb_constraint=None,
                    gs_spectrum=gs_eff_d,
                    gs_scale=gs_scale_list[d],
                    gs_stoichiometry=gs_stoichiometry,
                    n_kinetic=int(np.count_nonzero(obs)),
                    compute_cov=True,
                    dof=dof_d,
                    is_noise_weighted=bool(use_weights),
                )
                new_to_old = np.flatnonzero(obs)
                sr_cov.gamma = {int(new_to_old[nk]): val for nk, val in sr_cov.gamma.items()}
                sr_cov.gamma_err = {int(new_to_old[nk]): val for nk, val in sr_cov.gamma_err.items()}
                sr_final_list[d] = sr_cov

    # Joint statistic
    res_vec_tot = _flat_residuals(R_list)
    total_obj = float(np.sum(res_vec_tot**2))
    if use_weights:
        # True statistical chi2 uses unit-weighted (un-equalized) sigma^-1 residuals!
        raw_chi2_sum = sum(
            float(np.sum(residual_vector(R_list[d], base_weights[d]) ** 2)) for d in range(m_ds)
        )
        stat_val = raw_chi2_sum / dof_tot if dof_tot > 0 else raw_chi2_sum
        stat_nl = raw_chi2_sum / dof_nl_tot if dof_nl_tot > 0 else raw_chi2_sum
        joint_stat = FitStatistic(
            kind="chi2_red",
            value=float(stat_val),
            n_points=n_pts_tot,
            n_nonlinear=n_nl_free,
            n_amplitudes=n_amps_tot,
            dof=dof_tot,
            weighted=True,
            value_nonlinear_dof=float(stat_nl),
            noise_source="joint",
            extra={"chi2": raw_chi2_sum, "dof_nonlinear": dof_nl_tot, "n_datasets": m_ds},
        )
    elif m_ds == 1 and eff_balance_mode == "none":
        joint_stat = FitStatistic(
            kind="ssr",
            value=total_obj,
            n_points=n_pts_tot,
            n_nonlinear=n_nl_free,
            n_amplitudes=n_amps_tot,
            dof=dof_tot,
            weighted=False,
            extra={"n_datasets": m_ds},
        )
    else:
        joint_stat = FitStatistic(
            kind="balanced_ssr",
            value=total_obj,
            n_points=n_pts_tot,
            n_nonlinear=n_nl_free,
            n_amplitudes=n_amps_tot,
            dof=dof_tot,
            weighted=False,
            extra={"n_datasets": m_ds, "balance_mode": eff_balance_mode},
        )

    # Huber-White / GLS sandwich covariance
    cov: np.ndarray | None = None
    param_errs = np.full(len(param_names), np.nan, dtype=float)
    if jac_mat is not None and np.any(free):
        v_blocks: list[np.ndarray] = []
        if use_weights:
            for d in range(m_ds):
                scale_d = float(alpha_eq[d] * dw_override[d])
                v_blocks.append(np.full(problems[d].D.size, scale_d**2, dtype=float))
        else:
            raw_no_eq = sum(
                float(
                    np.sum(
                        (residual_vector(R_list[d], base_weights[d]) * float(dw_override[d] * w_noise[d]))
                        ** 2
                    )
                )
                for d in range(m_ds)
            )
            c_hat = raw_no_eq / max(dof_tot, 1)
            for d in range(m_ds):
                scale_d = float(alpha_eq[d])
                v_blocks.append(np.full(problems[d].D.size, (scale_d**2) * c_hat, dtype=float))
        v_vec = np.concatenate(v_blocks)
        cov = sandwich_covariance_from_jacobian(jac_mat, v_vec)
        if cov is not None:
            diag = np.diag(cov)
            with np.errstate(invalid="ignore"):
                param_errs[free] = np.sqrt(np.where(diag >= 0, diag, np.nan))

    # Optional lifetime sorting for Global fits when default c0 & unconstrained spectra are used
    has_any_constraints = (
        (shared_constraints is not None and shared_constraints.has_constraints)
        or any(c.has_constraints for c in ds_constraints)
        or any(g is not None for g in gsb_constraints)
        or (sign_mask is not None)
    )
    permutation: np.ndarray | None = None
    sort_allowed = (mt is not ModelType.TARGET) and (not has_custom_c0) and (not has_any_constraints)
    taus_final = np.asarray(taus_u, dtype=float).copy()
    tau_err_final = param_errs[:n_lt].copy()
    tau_fixed_final = fixed_mask[:n_lt].copy()
    if sort_allowed:
        order = np.argsort(np.where(np.isfinite(taus_final), taus_final, np.inf), kind="stable")
        if not np.array_equal(order, np.arange(taus_final.size)):
            permutation = order
            taus_final = taus_final[order]
            tau_err_final = tau_err_final[order]
            tau_fixed_final = tau_fixed_final[order]
            for d in range(m_ds):
                n_art_d = 3 if cas_in[d] else 0
                col_perm = (
                    order
                    if n_art_d == 0
                    else np.concatenate([order, np.arange(n_lt, n_lt + n_art_d)])
                )
                C_full_list[d] = C_full_list[d][:, col_perm]
                S_list[d] = S_list[d][:, col_perm]
                observable_masks[d] = observable_masks[d][order]
            if S_shared is not None:
                S_shared = S_shared[:, order]
            K_mat = base_model.rate_matrix(taus_final)

    t0_errs = np.array(
        [np.nan if t0_indices[d] is None else float(param_errs[t0_indices[d]]) for d in range(m_ds)],
        dtype=float,
    )
    irf_errs = np.array(
        [np.nan if irf_indices[d] is None else float(param_errs[irf_indices[d]]) for d in range(m_ds)],
        dtype=float,
    )
    if eta_slice is not None:
        eta_errs = param_errs[eta_slice].copy()
        eta_fixed_final = fixed_mask[eta_slice].copy()
    else:
        eta_errs = None
        eta_fixed_final = None

    # Target identifiability diagnostics
    identifiable: bool | None = None
    unidentified_params: list[str] = []
    lam = None
    if mt is ModelType.TARGET:
        lam = np.sort(np.real(eigen_decomposition(K_mat)[0]))
        free_lt = ~tau_fixed_final
        if not np.any(free_lt):
            identifiable = True
        elif cov is None:
            identifiable = False
            unidentified_params = [param_names[i] for i in np.flatnonzero(free_lt)]
        else:
            rel = tau_err_final[free_lt] / np.maximum(np.abs(taus_final[free_lt]), 1e-12)
            bad_lt = np.flatnonzero(free_lt)[(~np.isfinite(rel)) | (rel > 10.0)]
            if bad_lt.size:
                identifiable = False
                unidentified_params = [param_names[i] for i in bad_lt]
            else:
                identifiable = True

    # Build per-dataset GSB/SE recovery and GlobalFit/TargetFit sub-results
    sub_class = TargetFit if mt is ModelType.TARGET else GlobalFit
    sub_results: list[GlobalFit | TargetFit] = []
    shared_bleach = None
    if mode_spec == "shared" and (gs_aligned_list[0] is not None or em_aligned_list[0] is not None):
        from .groundstate import compute_absolute_spectra

        gs_for_sh_bleach = gs_aligned_list[0]
        if shared_constraints is not None and shared_constraints.warp_slots:
            sh_warp = p_full[shared_warp_slice] if shared_warp_slice is not None else None
            _, gs_w_sh = shared_constraints.evaluate_references(sh_warp)
            if gs_w_sh is not None:
                gs_for_sh_bleach = gs_w_sh

        shared_bleach = compute_absolute_spectra(
            np.asarray(S_shared, dtype=float),
            gs_spectrum=gs_for_sh_bleach,
            f=gs_stoichiometry,
            gs_scale=gs_scale_list[0],
            em_spectrum=em_aligned_list[0],
            probe=shared_probe,
            probe_unit=problems[0].probe_unit,
            emissive_mask=emissive_mask,
            method=gs_method,
            clip_negative=clip_negative,
            model_type=str(mt),
            allow_das=allow_das,
        )

    shared_fs_info = None
    shared_zw_info = None
    shared_sm_info = None
    shared_ref_raw = None
    if mode_spec == "shared" and shared_constraints is not None and shared_constraints.has_constraints and sr_shared_final is not None:
        sh_wp = p_full[shared_warp_slice] if shared_warp_slice is not None else None
        sh_we = param_errs[shared_warp_slice] if shared_warp_slice is not None else None
        shared_fs_info = build_fixed_spectra_info(
            shared_constraints, sr_shared_final, warp_params=sh_wp, warp_errs=sh_we
        )
        shared_zw_info = (
            {int(k): list(v) for k, v in shared_constraints.zero_windows.items()}
            if shared_constraints.zero_windows
            else None
        )
        shared_sm_info = (
            None if shared_constraints.sign_mask is None else shared_constraints.sign_mask.copy()
        )
        if shared_constraints.references:
            shared_ref_raw = {
                int(k): (pref.x_raw.copy(), pref.y_raw.copy())
                for k, pref in shared_constraints.references.items()
            }

    for d in range(m_ds):
        n_art_d = 3 if cas_in[d] else 0
        prob_d = problems[d]
        sub_nl_dof = int(n_nl_free) if m_ds == 1 else int(np.count_nonzero(~tau_fixed_final))
        sub_n_amp = n_amp_list[d] if mode_spec == "independent" else int(
            (sr_shared_final.n_amplitudes if sr_shared_final is not None else int(prob_d.D.shape[1] * n_comp_eff))
            + int(prob_d.D.shape[1] * n_art_d)
        )
        if use_weights:
            sub_chi2 = float(np.sum(residual_vector(R_list[d], base_weights[d]) ** 2))
            sub_dof = base_weights[d].n_points - sub_nl_dof - sub_n_amp
            sub_stat = FitStatistic(
                kind="chi2_red",
                value=sub_chi2 / sub_dof if sub_dof > 0 else sub_chi2,
                n_points=base_weights[d].n_points,
                n_nonlinear=sub_nl_dof,
                n_amplitudes=sub_n_amp,
                dof=sub_dof,
                weighted=True,
                value_nonlinear_dof=sub_chi2 / max(base_weights[d].n_points - sub_nl_dof, 1),
                noise_source=prob_d.noise_source,
            )
        else:
            sub_ssr = float(np.sum(residual_vector(R_list[d], base_weights[d]) ** 2))
            sub_dof = base_weights[d].n_points - sub_nl_dof - sub_n_amp
            sub_stat = FitStatistic(
                kind="ssr",
                value=sub_ssr,
                n_points=base_weights[d].n_points,
                n_nonlinear=sub_nl_dof,
                n_amplitudes=sub_n_amp,
                dof=sub_dof,
                weighted=False,
            )

        sub_extra: dict[str, Any] = {}
        if mode_spec == "shared":
            if shared_fs_info is not None:
                sub_extra["fixed_spectra_info"] = shared_fs_info
                sub_extra["reference_spectra"] = shared_ref_raw
            if shared_zw_info is not None:
                sub_extra["zero_windows"] = shared_zw_info
            if shared_sm_info is not None:
                sub_extra["sign_mask"] = shared_sm_info
        else:
            c_d = ds_constraints[d]
            sr_d = sr_final_list[d]
            if c_d.has_constraints and sr_d is not None:
                wp_d = p_full[ds_warp_slices[d]] if ds_warp_slices[d] is not None else None
                we_d = param_errs[ds_warp_slices[d]] if ds_warp_slices[d] is not None else None
                sub_fs_info = build_fixed_spectra_info(c_d, sr_d, warp_params=wp_d, warp_errs=we_d)
                if sub_fs_info is not None:
                    sub_extra["fixed_spectra_info"] = sub_fs_info
                    sub_extra["reference_spectra"] = {
                        int(k): (pref.x_raw.copy(), pref.y_raw.copy())
                        for k, pref in c_d.references.items()
                    }
                if c_d.zero_windows:
                    sub_extra["zero_windows"] = {int(k): list(v) for k, v in c_d.zero_windows.items()}
                if c_d.sign_mask is not None:
                    sub_extra["sign_mask"] = c_d.sign_mask.copy()
        if mode_spec == "shared" and shared_bleach is not None:
            sub_extra.update(
                {
                    "S_abs": float(eta_u[d]) * shared_bleach.S_abs,
                    "gs_scale": float(eta_u[d]) * np.asarray(shared_bleach.gs_scale)
                    if np.ndim(shared_bleach.gs_scale) > 0
                    else float(eta_u[d]) * float(shared_bleach.gs_scale),
                    "em_scale": None
                    if shared_bleach.em_scale is None
                    else float(eta_u[d]) * np.asarray(shared_bleach.em_scale),
                    "a_min": float(eta_u[d]) * float(shared_bleach.a_min),
                    "a_max": float(eta_u[d]) * float(shared_bleach.a_max)
                    if shared_bleach.a_max is not None
                    else None,
                    "gs_source": "supplied",
                    "gs_stoichiometry": shared_bleach.f,
                    "bleach_method": shared_bleach.method,
                }
            )
        elif mode_spec == "independent" and (
            gs_aligned_list[d] is not None or em_aligned_list[d] is not None
        ):
            from .groundstate import _resolve_stoichiometry, compute_absolute_spectra

            f_base = _resolve_stoichiometry(gs_stoichiometry, n_comp_eff)
            f_eff = np.where(observable_masks[d], f_base, 0.0)
            bleach_d = compute_absolute_spectra(
                S_list[d][:, :n_comp_eff],
                gs_spectrum=gs_aligned_list[d],
                f=f_eff,
                gs_scale=gs_scale_list[d],
                em_spectrum=em_aligned_list[d],
                probe=prob_d.probe,
                probe_unit=prob_d.probe_unit,
                emissive_mask=emissive_mask,
                method=gs_method,
                clip_negative=clip_negative,
                model_type=str(mt),
                allow_das=allow_das,
            )
            sub_extra.update(
                {
                    "S_abs": bleach_d.S_abs,
                    "gs_scale": bleach_d.gs_scale,
                    "em_scale": bleach_d.em_scale,
                    "a_min": bleach_d.a_min,
                    "a_max": bleach_d.a_max,
                    "gs_source": "supplied",
                    "gs_stoichiometry": bleach_d.f,
                    "bleach_method": bleach_d.method,
                }
            )

        if mt is ModelType.TARGET and scheme_obj is not None:
            sub_extra.update(
                {
                    "scheme_key": scheme_obj.key,
                    "scheme_label": scheme_obj.label,
                    "scheme_text": scheme_obj.source_text or None,
                    "K": K_mat,
                    "eigenvalues": lam,
                }
            )

        sub_fit = sub_class(
            taus=taus_final.copy(),
            tau_err=tau_err_final.copy(),
            is_fixed=tau_fixed_final.copy(),
            S=S_list[d],
            R=R_list[d],
            C=C_full_list[d],
            model_type=str(mt),
            t=prob_d.t,
            probe=prob_d.probe,
            t0=float(t0_u[d]),
            t0_err=None if np.isnan(t0_errs[d]) else float(t0_errs[d]),
            irf_fwhm=None if irf_u[d] is None else float(irf_u[d]),
            irf_err=None if np.isnan(irf_errs[d]) else float(irf_errs[d]),
            statistic=sub_stat,
            report=report,
            weights=base_weights[d],
            param_names=list(base_model.lifetime_names()),
            initial_params=taus_parsed.copy(),
            bounds=(lo_arr[:n_lt].copy(), hi_arr[:n_lt].copy()),
            n_components=n_comp_eff,
            n_artifact=n_art_d,
            delay_range=prob_d.delay_range,
            probe_range=prob_d.probe_range,
            t_min=prob_d.t_min,
            detector=int(prob_d.detector),
            source=prob_d.source,
            sorted_by_lifetime=permutation is not None,
            permutation=permutation,
            settings={
                "noise_source": prob_d.noise_source,
                "time_unit": prob_d.time_unit,
                "probe_unit": prob_d.probe_unit,
                "probe_label": prob_d.probe_label,
                "signal_unit": prob_d.signal_unit,
                "data_type": prob_d.meta.get("data_type"),
                "label": ds_labels[d],
                "eta": float(eta_u[d]),
                "c0": c0_list[d].tolist(),
                "observable_species": observable_masks[d].tolist(),
                "orig_time_unit": prob_d.meta.get("orig_time_unit"),
                "time_scale_factor": prob_d.meta.get("time_scale_factor"),
                **({"preview": True} if preview else {}),
            },
            **sub_extra,
        )
        sub_results.append(sub_fit)

    parent_kwargs: dict[str, Any] = {
        "taus": taus_final,
        "tau_err": tau_err_final,
        "is_fixed": tau_fixed_final,
        "model_type": str(mt),
        "spectra_mode": mode_spec,
        "datasets": sub_results,
        "labels": ds_labels,
        "c0_list": c0_list,
        "S": S_shared,
        "probe": shared_probe,
        "S_abs": shared_bleach.S_abs if shared_bleach is not None else None,
        "gs_scale": shared_bleach.gs_scale if shared_bleach is not None else None,
        "em_scale": shared_bleach.em_scale if shared_bleach is not None else None,
        "gs_source": "supplied" if (mode_spec == "shared" and shared_bleach is not None) else None,
        "a_min": shared_bleach.a_min if shared_bleach is not None else None,
        "a_max": shared_bleach.a_max if shared_bleach is not None else None,
        "gs_stoichiometry": shared_bleach.f if shared_bleach is not None else None,
        "bleach_method": shared_bleach.method if shared_bleach is not None else None,
        "etas": eta_u if mode_spec == "shared" else None,
        "eta_err": eta_errs,
        "eta_is_fixed": eta_fixed_final,
        "t0s": np.asarray(t0_u, dtype=float),
        "t0_errs": t0_errs,
        "t0_mode": t0_mode,
        "irf_fwhms": list(irf_u),
        "irf_errs": irf_errs,
        "irf_mode": irf_mode,
        "dataset_weights": ds_eff_weights,
        "alpha_equalize": alpha_eq,
        "estimated_sigmas": est_sigmas,
        "balance_mode": eff_balance_mode,
        "equalize_dataset_weights": bool(equalize_dataset_weights),
        "statistic": joint_stat,
        "report": report,
        "param_names": param_names,
        "initial_params": p_initial,
        "bounds": (lo_arr, hi_arr),
        "covariance": cov,
        "n_components": n_comp_eff,
        "sorted_by_lifetime": permutation is not None,
        "permutation": permutation,
        "fixed_spectra_info": shared_fs_info,
        "zero_windows": shared_zw_info,
        "sign_mask": shared_sm_info,
        "reference_spectra": shared_ref_raw,
        "settings": {
            "time_unit": problems[0].time_unit,
            "use_weights": bool(use_weights),
            "balance": bal_req,
            "align_time_units": bool(align_time_units),
            "align_probes": align_probes,
            "expanded_from_single_dataset": bool(expanded_single),
            "detectors": single_dets if expanded_single else [sp.detector for sp in specs],
            **({"constrain_esa_positive": True} if any(g is not None for g in gsb_constraints) else {}),
            **({"preview": True} if preview else {}),
        },
    }

    if mt is ModelType.TARGET and scheme_obj is not None:
        res = JointTargetFit(
            **parent_kwargs,
            scheme_key=scheme_obj.key,
            scheme_label=scheme_obj.label,
            scheme_text=scheme_obj.source_text or None,
            K=K_mat,
            eigenvalues=lam,
            identifiable=identifiable,
            unidentified_params=unidentified_params,
        )
    else:
        res = JointGlobalFit(**parent_kwargs)

    res.log_summary()
    return res


def fit_global_joint(
    datasets,
    *,
    n_components: int | None = None,
    model_type=None,
    taus=None,
    spectra_mode: Literal["independent", "shared"] = "independent",
    detectors=None,
    c0=None,
    etas=None,
    eta_fixed=None,
    fit_t0=False,
    fit_irf=False,
    t0=0.0,
    irf_fwhm=None,
    coherent_artifact=False,
    use_weights: bool | None = None,
    balance: Literal["auto", "rms", "none"] = "auto",
    equalize_dataset_weights: bool = True,
    dataset_weights=None,
    delay_range=None,
    probe_range=None,
    t_min=None,
    align_time_units: bool = True,
    align_probes: Literal["strict", "interpolate"] = "strict",
    labels=None,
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
    fixed=None,
    bounds=None,
    dead_population_tol: float = 1e-2,
    **driver_kwargs,
) -> JointGlobalFit:
    """Fit multiple datasets or detector channels jointly with shared lifetimes."""
    return _solve_joint_core(
        datasets=datasets,
        model_type=model_type,
        n_components=n_components,
        taus=taus,
        spectra_mode=spectra_mode,
        detectors=detectors,
        c0=c0,
        etas=etas,
        eta_fixed=eta_fixed,
        fit_t0=fit_t0,
        fit_irf=fit_irf,
        t0=t0,
        irf_fwhm=irf_fwhm,
        coherent_artifact=coherent_artifact,
        use_weights=use_weights,
        balance=balance,
        equalize_dataset_weights=equalize_dataset_weights,
        dataset_weights=dataset_weights,
        delay_range=delay_range,
        probe_range=probe_range,
        t_min=t_min,
        align_time_units=align_time_units,
        align_probes=align_probes,
        labels=labels,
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
        fixed=fixed,
        bounds=bounds,
        preview=False,
        dead_population_tol=dead_population_tol,
        **driver_kwargs,
    )


def fit_target_joint(
    datasets,
    *,
    scheme,
    taus=None,
    spectra_mode: Literal["independent", "shared"] = "independent",
    detectors=None,
    c0=None,
    etas=None,
    eta_fixed=None,
    fit_t0=False,
    fit_irf=False,
    t0=0.0,
    irf_fwhm=None,
    coherent_artifact=False,
    use_weights: bool | None = None,
    balance: Literal["auto", "rms", "none"] = "auto",
    equalize_dataset_weights: bool = True,
    dataset_weights=None,
    delay_range=None,
    probe_range=None,
    t_min=None,
    align_time_units: bool = True,
    align_probes: Literal["strict", "interpolate"] = "strict",
    labels=None,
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
    fixed=None,
    bounds=None,
    dead_population_tol: float = 1e-2,
    **driver_kwargs,
) -> JointTargetFit:
    """Fit multiple datasets jointly over a shared compartmental ``TargetScheme``."""
    return _solve_joint_core(
        datasets=datasets,
        model_type="Target",
        scheme=scheme,
        taus=taus,
        spectra_mode=spectra_mode,
        detectors=detectors,
        c0=c0,
        etas=etas,
        eta_fixed=eta_fixed,
        fit_t0=fit_t0,
        fit_irf=fit_irf,
        t0=t0,
        irf_fwhm=irf_fwhm,
        coherent_artifact=coherent_artifact,
        use_weights=use_weights,
        balance=balance,
        equalize_dataset_weights=equalize_dataset_weights,
        dataset_weights=dataset_weights,
        delay_range=delay_range,
        probe_range=probe_range,
        t_min=t_min,
        align_time_units=align_time_units,
        align_probes=align_probes,
        labels=labels,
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
        fixed=fixed,
        bounds=bounds,
        preview=False,
        dead_population_tol=dead_population_tol,
        **driver_kwargs,
    )


def preview_global_joint(
    datasets,
    *,
    taus,
    model_type=None,
    scheme=None,
    spectra_mode: Literal["independent", "shared"] = "independent",
    detectors=None,
    c0=None,
    etas=None,
    t0=0.0,
    irf_fwhm=None,
    coherent_artifact=False,
    use_weights: bool | None = None,
    balance: Literal["auto", "rms", "none"] = "auto",
    equalize_dataset_weights: bool = True,
    dataset_weights=None,
    delay_range=None,
    probe_range=None,
    t_min=None,
    align_time_units: bool = True,
    align_probes: Literal["strict", "interpolate"] = "strict",
    labels=None,
    fixed_spectra=None,
    zero_windows=None,
    sign_mask=None,
    dead_population_tol: float = 1e-2,
) -> JointGlobalFit:
    """Evaluate a joint multi-dataset kinetic model without optimising."""
    mt = "Target" if scheme is not None else model_type
    return _solve_joint_core(
        datasets=datasets,
        model_type=mt,
        scheme=scheme,
        taus=taus,
        spectra_mode=spectra_mode,
        detectors=detectors,
        c0=c0,
        etas=etas,
        fit_t0=False,
        fit_irf=False,
        t0=t0,
        irf_fwhm=irf_fwhm,
        coherent_artifact=coherent_artifact,
        use_weights=use_weights,
        balance=balance,
        equalize_dataset_weights=equalize_dataset_weights,
        dataset_weights=dataset_weights,
        delay_range=delay_range,
        probe_range=probe_range,
        t_min=t_min,
        align_time_units=align_time_units,
        align_probes=align_probes,
        labels=labels,
        fixed_spectra=fixed_spectra,
        zero_windows=zero_windows,
        sign_mask=sign_mask,
        preview=True,
        dead_population_tol=dead_population_tol,
    )
