"""Generate standalone, reproducible Python scripts from PyRATE-TA results.

Composes PyMORGAN's dataset provenance (``Dataset1D.to_python_script``) with
PyRATE-TA kinetic fitting (``fit_global`` / ``fit_target`` / ``preview_global``)
or Lifetime Density Analysis (``solve_lda``), optional GSB/SE recovery,
publication plots, and commented-out export calls.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np


def _is_lda(result: Any) -> bool:
    return hasattr(result, "tau_grid") and hasattr(result, "S_map")


def _is_joint(result: Any) -> bool:
    return hasattr(result, "datasets") and hasattr(result, "taus")


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute from ``KineticFit``/``LDAResult`` or ``LoadedFit.meta``."""
    val = getattr(obj, name, None)
    if val is not None:
        return val
    meta = getattr(obj, "meta", None)
    if isinstance(meta, dict) and name in meta:
        mval = meta[name]
        if mval is not None:
            return mval
    return default


def _fmt_py(val: Any) -> str:
    """Format a Python literal safely, emitting ``np.inf``/``np.nan`` for non-finite floats."""
    if val is None:
        return "None"
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, (int, np.integer)):
        return repr(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f):
            return "np.nan"
        if math.isinf(f):
            return "np.inf" if f > 0 else "-np.inf"
        return repr(f)
    if isinstance(val, Path):
        return repr(str(val))
    if isinstance(val, str):
        return repr(val)
    if isinstance(val, tuple):
        inner = ", ".join(_fmt_py(v) for v in val)
        if len(val) == 1:
            inner += ","
        return f"({inner})"
    if isinstance(val, (list, np.ndarray)):
        seq = val.tolist() if isinstance(val, np.ndarray) else val
        return "[" + ", ".join(_fmt_py(v) for v in seq) + "]"
    return repr(val)


def _fmt_array_literal(arr: Any) -> str:
    """Return a compact ``np.array([...], dtype=float)`` expression."""
    vals = np.asarray(arr, dtype=float).ravel().tolist()
    return f"np.array({_fmt_py(vals)}, dtype=float)"


def _fmt_call(lhs: str, fn: str, args: list[str], kwargs: list[tuple[str, str]]) -> list[str]:
    """Format a Python call cleanly across one or multiple lines."""
    parts = list(args) + [f"{k}={v}" for k, v in kwargs]
    one_line = f"{lhs}{fn}({', '.join(parts)})"
    if len(parts) <= 2 and len(one_line) <= 96 and "\n" not in one_line:
        return [one_line]
    lines = [f"{lhs}{fn}("]
    for p in parts:
        lines.append(f"    {p},")
    lines.append(")")
    return lines


def _pyrate_settings_overrides(result: Any) -> dict[str, Any]:
    """Return non-default PyRATE-TA settings relevant to reproducible analysis."""
    from ..settings import Settings, get_settings

    try:
        cur = get_settings().to_dict()
        defaults = Settings().to_dict()
    except Exception:
        return {}

    relevant_keys = (
        "n_components",
        "model_type",
        "time_limits",
        "ftol",
        "xtol",
        "max_iterations",
        "use_noise_weights",
        "irf_mode",
        "irf_fwhm",
        "lda_regulariser",
        "lda_alpha_method",
        "lda_alpha",
        "lda_lambda",
        "lda_nef",
        "lda_maxent_prior",
        "lda_points_per_decade",
        "lda_penalty",
    )
    diffs: dict[str, Any] = {}
    for k in relevant_keys:
        if k in cur and k in defaults and cur[k] != defaults[k]:
            diffs[k] = cur[k]
    return diffs


def _strip_pymorgan_header(pm_script: str) -> tuple[list[str], list[str], list[str]]:
    """Split a PyMORGAN script into (extra_imports, settings_lines, body_lines)."""
    raw_lines = pm_script.splitlines()
    extra_imports: list[str] = []
    settings_lines: list[str] = []
    body_lines: list[str] = []

    i = 0
    while i < len(raw_lines):
        s = raw_lines[i].strip()
        if s.startswith("#!") or s.startswith("# Auto-generated") or s == "":
            i += 1
            continue
        break

    in_settings = False
    while i < len(raw_lines):
        line = raw_lines[i]
        s = line.strip()
        if s in ("import numpy as np", "import pymorgan as pm"):
            i += 1
            continue
        if s.startswith("from pymorgan"):
            extra_imports.append(line)
            i += 1
            continue
        if s.startswith("# Settings overrides") or s.startswith("pm.update_settings("):
            in_settings = True
            settings_lines.append(line)
            if s.startswith("pm.update_settings(") and s.endswith(")"):
                in_settings = False
            i += 1
            continue
        if in_settings:
            settings_lines.append(line)
            if s == ")":
                in_settings = False
            i += 1
            continue
        body_lines.append(line)
        i += 1

    while body_lines and body_lines[0].strip() == "":
        body_lines.pop(0)
    while body_lines and body_lines[-1].strip() == "":
        body_lines.pop()

    return extra_imports, settings_lines, body_lines


def _dataset_block(
    result: Any,
    dataset: Any = None,
    *,
    include_settings: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Build dataset loading + preprocessing lines, composing PyMORGAN provenance if available."""
    if dataset is not None and hasattr(dataset, "to_python_script"):
        try:
            pm_script = dataset.to_python_script(
                include_plot=False,
                include_settings=include_settings,
            )
            return _strip_pymorgan_header(pm_script)
        except Exception:
            pass

    settings = _attr(result, "settings", {}) or {}
    source = _attr(result, "source", None)
    data_type = settings.get("data_type") if isinstance(settings, dict) else None
    data_type = data_type or "PDAT"

    lines: list[str] = []
    if source:
        src_expr = repr(str(source))
    else:
        src_expr = repr("path/to/dataset.pdat")
        lines.append("# NOTE: Original dataset path was unavailable; replace with your input file.")
    lines.append("# Load dataset")
    lines.append(f"ds = pm.load_1D({src_expr}, data_type={data_type!r})")
    return [], [], lines


def _resolve_recover_gsb(result: Any, dataset: Any, recover_gsb: bool | None) -> bool:
    if recover_gsb is not None:
        return bool(recover_gsb)
    if _attr(result, "S_abs") is not None:
        return True
    if _attr(result, "gs_source") == "supplied":
        return True
    if _attr(result, "gs_scale") is not None or _attr(result, "em_scale") is not None:
        return True
    if dataset is not None and (
        getattr(dataset, "gs_spectrum", None) is not None
        or getattr(dataset, "gs_path", None) is not None
        or getattr(dataset, "gs_raw", None) is not None
        or getattr(dataset, "em_spectrum", None) is not None
        or getattr(dataset, "em_path", None) is not None
        or getattr(dataset, "em_raw", None) is not None
    ):
        model_type = str(_attr(result, "model_type", ""))
        return not model_type.lower().startswith("parallel")
    return False


def _reference_loading_lines(
    *,
    var_name: str,
    label: str,
    path_val: str | None,
    raw_val: Any,
    grid_val: Any,
    filename_val: str | None,
    probe_expr: str,
    extra_imports: list[str],
) -> tuple[list[str], bool]:
    """Return lines defining ``var_name`` on ``probe_expr``, plus whether available."""
    ref_imp = "from pyrate_ta.io.reference import interpolate_reference_spectrum, load_reference_spectrum"
    lines: list[str] = []

    if path_val:
        if ref_imp not in extra_imports:
            extra_imports.append(ref_imp)
        lines.append(f"x_{var_name}, y_{var_name} = load_reference_spectrum({_fmt_py(str(path_val))})")
        lines.append(f"{var_name} = interpolate_reference_spectrum(x_{var_name}, y_{var_name}, {probe_expr})")
        return lines, True

    if raw_val is not None:
        try:
            xr, yr = raw_val
            xr_arr = np.asarray(xr, dtype=float).ravel()
            yr_arr = np.asarray(yr, dtype=float).ravel()
            if xr_arr.size == yr_arr.size and 0 < xr_arr.size <= 500:
                if ref_imp not in extra_imports:
                    extra_imports.append(ref_imp)
                lines.append(
                    f"# {label} spectrum embedded inline from memory (origin: {filename_val or 'array'})"
                )
                lines.append(f"x_{var_name} = {_fmt_array_literal(xr_arr)}")
                lines.append(f"y_{var_name} = {_fmt_array_literal(yr_arr)}")
                lines.append(
                    f"{var_name} = interpolate_reference_spectrum(x_{var_name}, y_{var_name}, {probe_expr})"
                )
                return lines, True
        except Exception:
            pass

    if grid_val is not None:
        arr = np.asarray(grid_val, dtype=float).ravel()
        if 0 < arr.size <= 500:
            if ref_imp not in extra_imports:
                extra_imports.append(ref_imp)
            lines.append(
                f"# {label} spectrum embedded inline on dataset probe grid (origin: {filename_val or 'array'})"
            )
            lines.append(f"_{var_name}_raw = {_fmt_array_literal(arr)}")
            lines.append(
                f"{var_name} = interpolate_reference_spectrum(ds.probe, _{var_name}_raw, {probe_expr})"
                f" if len(_{var_name}_raw) != len({probe_expr}) else _{var_name}_raw"
            )
            return lines, True

    if filename_val:
        if ref_imp not in extra_imports:
            extra_imports.append(ref_imp)
        lines.append(
            f"# NOTE: Original {label.lower()} spectrum was loaded in memory from {filename_val!r}; "
            "update the path if needed."
        )
        lines.append(f"x_{var_name}, y_{var_name} = load_reference_spectrum({filename_val!r})")
        lines.append(f"{var_name} = interpolate_reference_spectrum(x_{var_name}, y_{var_name}, {probe_expr})")
        return lines, True

    return lines, False


def _format_ref_spec_expr(
    entry: dict[str, Any],
    ref_var_expr: str,
) -> str:
    """Format a compact ``pr.ReferenceSpectrumSpec(...)`` constructor expression."""
    kw: list[str] = []
    sc_mode = entry.get("scale_mode", "free")
    if sc_mode == "fixed":
        kw.append(f"scale={_fmt_py(float(entry.get('scale', 1.0)))}")
    elif sc_mode == "non_negative":
        kw.append("scale='non_negative'")

    kind_v = entry.get("kind", "difference")
    if kind_v != "difference":
        kw.append(f"kind={_fmt_py(str(kind_v))}")

    wmode = entry.get("warp_mode", "constant")
    if wmode != "constant":
        kw.append(f"warp_mode={_fmt_py(str(wmode))}")

    fit_sh = entry.get("fit_shift", False)
    if fit_sh:
        kw.append(f"fit_shift={_fmt_py(fit_sh)}")

    coeffs = entry.get("shift_init") if fit_sh else entry.get("shift_coeffs")
    if coeffs is None:
        coeffs = entry.get("shift_coeffs") or [0.0]
    coeffs_f = [float(v) for v in coeffs]
    if any(abs(v) > 0.0 for v in coeffs_f):
        sh_val: Any = coeffs_f[0] if len(coeffs_f) == 1 else coeffs_f
        kw.append(f"shift={_fmt_py(sh_val)}")

    if not entry.get("apply_shared_warp_to_gs", True):
        kw.append("apply_shared_warp_to_gs=False")

    lbl = entry.get("label")
    if lbl:
        kw.append(f"label={_fmt_py(str(lbl))}")
    src_p = entry.get("source_path")
    if src_p:
        kw.append(f"source_path={_fmt_py(str(src_p))}")

    if not kw:
        return f"pr.ReferenceSpectrumSpec({ref_var_expr})"
    return f"pr.ReferenceSpectrumSpec({ref_var_expr}, {', '.join(kw)})"


def _spectral_constraints_lines(
    result: Any,
    *,
    prefix: str = "",
    extra_imports: list[str],
) -> tuple[list[str], str | None, str | None, str | None]:
    """Emit Python setup lines for ``fixed_spectra``, ``zero_windows``, and ``sign_mask``."""
    fs_info = _attr(result, "fixed_spectra_info", None)
    ref_curves = _attr(result, "reference_spectra", None) or {}
    zw = _attr(result, "zero_windows", None)
    sm = _attr(result, "sign_mask", None)
    has_sm = sm is not None and bool(np.any(np.atleast_1d(np.asarray(sm, dtype=int)) != 0))

    if not fs_info and not zw and not has_sm:
        return [], None, None, None

    lines: list[str] = []
    fs_var: str | None = None
    zw_var: str | None = None
    sm_var: str | None = None

    if isinstance(fs_info, dict) and fs_info:
        load_imp = "from pyrate_ta.io.reference import load_reference_spectrum"
        fs_var = f"fixed_spectra{prefix}"
        spec_entries: list[str] = []
        for k_raw in sorted(fs_info.keys(), key=lambda x: int(x)):
            k_i = int(k_raw)
            entry = fs_info[k_raw]
            src_p = entry.get("source_path")
            rx_ry = ref_curves.get(k_i) if isinstance(ref_curves, dict) else None
            if rx_ry is None and isinstance(ref_curves, dict):
                rx_ry = ref_curves.get(str(k_i))

            var_x = f"x_ref{prefix}_{k_i}"
            var_y = f"y_ref{prefix}_{k_i}"
            if src_p:
                if load_imp not in extra_imports:
                    extra_imports.append(load_imp)
                lines.append(f"{var_x}, {var_y} = load_reference_spectrum({_fmt_py(str(src_p))})")
                ref_expr = f"({var_x}, {var_y})"
            elif rx_ry is not None:
                rx_arr = np.asarray(rx_ry[0], dtype=float).ravel()
                ry_arr = np.asarray(rx_ry[1], dtype=float).ravel()
                lines.append(f"{var_x} = {_fmt_array_literal(rx_arr)}")
                lines.append(f"{var_y} = {_fmt_array_literal(ry_arr)}")
                ref_expr = f"({var_x}, {var_y})"
            else:
                lines.append(f"# NOTE: Reference spectrum for species {k_i} unavailable; replace path below.")
                if load_imp not in extra_imports:
                    extra_imports.append(load_imp)
                lines.append(f"{var_x}, {var_y} = load_reference_spectrum('path/to/reference_{k_i}.csv')")
                ref_expr = f"({var_x}, {var_y})"

            spec_expr = _format_ref_spec_expr(entry, ref_expr)
            spec_entries.append(f"    {k_i}: {spec_expr},")

        lines.append(f"{fs_var} = {{")
        lines.extend(spec_entries)
        lines.append("}")

    if isinstance(zw, dict) and zw:
        zw_var = f"zero_windows{prefix}"
        zw_norm = {int(k): [tuple(float(v) for v in pair) for pair in wins] for k, wins in zw.items()}
        lines.append(f"{zw_var} = {_fmt_py(zw_norm)}")

    if has_sm:
        sm_var = f"sign_mask{prefix}"
        sm_list = [int(v) for v in np.atleast_1d(np.asarray(sm, dtype=int)).ravel().tolist()]
        lines.append(f"{sm_var} = {_fmt_py(sm_list)}")

    return lines, fs_var, zw_var, sm_var


def _discrete_fit_block(
    result: Any,
    dataset: Any,
    *,
    include_plots: bool,
    include_exports: bool,
    export_dir: str | Path | None,
    recover_gsb: bool | None,
    preview: bool | None,
    extra_imports: list[str],
) -> list[str]:
    """Generate fit, GSB/SE recovery, plots, and export sections for a KineticFit/LoadedFit."""
    lines: list[str] = []
    settings = _attr(result, "settings", {}) or {}
    if not isinstance(settings, dict):
        settings = {}
    is_preview = bool(preview) if preview is not None else bool(settings.get("preview", False))

    model_type = str(_attr(result, "model_type", "Sequential"))
    n_components = int(_attr(result, "n_components", 0) or len(_attr(result, "taus", [])))
    taus = np.asarray(_attr(result, "taus", []), dtype=float).ravel()
    is_fixed = np.asarray(_attr(result, "is_fixed", np.zeros_like(taus, dtype=bool)), dtype=bool).ravel()
    permutation = _attr(result, "permutation", None)
    param_names = [str(p) for p in (_attr(result, "param_names", []) or [])]
    initial_params = _attr(result, "initial_params", None)
    bounds = _attr(result, "bounds", None)

    fit_t0 = any(p.lower() == "t0" for p in param_names)
    fit_irf = any("irf" in p.lower() or "fwhm" in p.lower() for p in param_names)
    n_tau_params = int(taus.size) if taus.size > 0 else max(
        len(param_names) - int(fit_t0) - int(fit_irf), 0
    )
    n_base_params = n_tau_params + int(fit_t0) + int(fit_irf)

    if initial_params is not None:
        init_arr = np.asarray(initial_params, dtype=float).ravel()
    else:
        init_arr = np.array([], dtype=float)

    if init_arr.size >= n_tau_params and n_tau_params > 0:
        init_taus = init_arr[:n_tau_params]
    else:
        init_taus = taus

    # Restore un-permuted fixed mask to match initial_params order when lifetimes were sorted
    if permutation is not None and is_fixed.size == n_tau_params:
        try:
            perm = np.asarray(permutation, dtype=int).ravel()
            if perm.size == is_fixed.size:
                inv_perm = np.argsort(perm)
                orig_fixed_taus = is_fixed[inv_perm]
            else:
                orig_fixed_taus = is_fixed
        except Exception:
            orig_fixed_taus = is_fixed
    else:
        orig_fixed_taus = is_fixed

    t0_val = float(_attr(result, "t0", 0.0) or 0.0)
    if fit_t0 and init_arr.size > n_tau_params:
        t0_init = float(init_arr[n_tau_params])
    else:
        t0_init = t0_val

    irf_val = _attr(result, "irf_fwhm", None)
    if fit_irf and init_arr.size > n_tau_params + int(fit_t0):
        irf_init: float | None = float(init_arr[n_tau_params + int(fit_t0)])
    else:
        irf_init = None if irf_val is None else float(irf_val)

    detector = int(_attr(result, "detector", 0) or 0)
    delay_range = _attr(result, "delay_range", None)
    probe_range = _attr(result, "probe_range", None)
    t_min = _attr(result, "t_min", None)
    n_artifact = int(_attr(result, "n_artifact", 0) or 0)
    coherent_artifact = n_artifact > 0

    weights_obj = _attr(result, "weights", None)
    if isinstance(weights_obj, dict):
        use_weights = bool(weights_obj.get("weighted", False))
    elif weights_obj is not None:
        use_weights = bool(getattr(weights_obj, "weighted", False))
    else:
        use_weights = False

    report_obj = _attr(result, "report", None)
    if isinstance(report_obj, dict):
        method = report_obj.get("method")
    elif report_obj is not None:
        method = getattr(report_obj, "method", None)
    else:
        method = None

    constrain_esa_positive = bool(settings.get("constrain_esa_positive", False))
    want_gsb = _resolve_recover_gsb(result, dataset, recover_gsb)
    if model_type.lower().startswith("parallel"):
        want_gsb = False

    scheme_text = _attr(result, "scheme_text", None)
    scheme_key = _attr(result, "scheme_key", None)
    is_target = model_type.lower().startswith("target") or bool(scheme_text or scheme_key)

    # Load reference spectra upfront if needed for in-fit constraint OR post-fit recovery
    gs_path = getattr(dataset, "gs_path", None) if dataset is not None else None
    gs_raw = getattr(dataset, "gs_raw", None) if dataset is not None else None
    gs_grid = getattr(dataset, "gs_spectrum", None) if dataset is not None else None
    gs_filename = getattr(dataset, "gs_filename", None) if dataset is not None else None

    em_path = getattr(dataset, "em_path", None) if dataset is not None else None
    em_raw = getattr(dataset, "em_raw", None) if dataset is not None else None
    em_grid = getattr(dataset, "em_spectrum", None) if dataset is not None else None
    em_filename = getattr(dataset, "em_filename", None) if dataset is not None else None

    gs_var_for_fit = False
    em_var_for_fit = False
    if constrain_esa_positive or want_gsb:
        gs_lines, has_gs_ref = _reference_loading_lines(
            var_name="gs_spec",
            label="Ground-state absorption",
            path_val=gs_path,
            raw_val=gs_raw,
            grid_val=gs_grid,
            filename_val=gs_filename,
            probe_expr="ds.probe",
            extra_imports=extra_imports,
        )
        em_lines, has_em_ref = _reference_loading_lines(
            var_name="em_spec",
            label="Steady-state emission",
            path_val=em_path,
            raw_val=em_raw,
            grid_val=em_grid,
            filename_val=em_filename,
            probe_expr="ds.probe",
            extra_imports=extra_imports,
        )
        if gs_lines or em_lines:
            lines.append("# Steady-state reference spectra")
            lines.extend(gs_lines)
            lines.extend(em_lines)
            lines.append("")
        gs_var_for_fit = has_gs_ref
        em_var_for_fit = has_em_ref

    if is_target:
        lines.append("# Target kinetic scheme")
        if scheme_text:
            clean_scheme = str(scheme_text).strip("\n")
            if "\n" in clean_scheme and '"""' not in clean_scheme:
                lines.append('scheme = pr.scheme_from_text("""')
                for sline in clean_scheme.splitlines():
                    lines.append(sline)
                lines.append('""".strip())')
            else:
                lines.append(f"scheme = pr.scheme_from_text({clean_scheme!r})")
            scheme_arg = "scheme"
        elif scheme_key:
            scheme_arg = repr(str(scheme_key))
        else:
            scheme_arg = "None  # FIXME: provide scheme"
        lines.append("")
    else:
        scheme_arg = None

    fit_kwargs: list[tuple[str, str]] = []
    if is_target:
        fit_kwargs.append(("scheme", scheme_arg or "None"))
    else:
        if not is_preview:
            fit_kwargs.append(("n_components", _fmt_py(n_components)))
        fit_kwargs.append(("model_type", _fmt_py(model_type)))

    if init_taus.size > 0:
        fit_kwargs.append(("taus", _fmt_py(init_taus.tolist())))
    if not is_preview:
        if fit_t0:
            fit_kwargs.append(("fit_t0", "True"))
        if fit_irf:
            fit_kwargs.append(("fit_irf", "True"))
    if t0_init != 0.0 or fit_t0:
        fit_kwargs.append(("t0", _fmt_py(t0_init)))
    if irf_init is not None:
        fit_kwargs.append(("irf_fwhm", _fmt_py(irf_init)))
    if coherent_artifact:
        fit_kwargs.append(("coherent_artifact", "True"))
    fit_kwargs.append(("use_weights", _fmt_py(use_weights)))
    if detector != 0:
        fit_kwargs.append(("detector", _fmt_py(detector)))
    if delay_range is not None:
        fit_kwargs.append(("delay_range", _fmt_py(tuple(delay_range))))
    if probe_range is not None:
        fit_kwargs.append(("probe_range", _fmt_py(tuple(probe_range))))
    if t_min is not None:
        fit_kwargs.append(("t_min", _fmt_py(float(t_min))))

    if not is_preview:
        # Parameter fixed mask (pass lifetime names or boolean mask)
        fixed_list = [bool(x) for x in orig_fixed_taus.tolist()]
        if any(fixed_list):
            if param_names and len(param_names) >= len(fixed_list):
                fixed_names = [p for p, f in zip(param_names[: len(fixed_list)], fixed_list, strict=True) if f]
                fit_kwargs.append(("fixed", _fmt_py(fixed_names)))
            else:
                fit_kwargs.append(("fixed", _fmt_py(fixed_list)))

        if bounds is not None and len(bounds) == 2:
            lo_b = [float(x) for x in np.asarray(bounds[0], dtype=float).ravel().tolist()[:n_base_params]]
            hi_b = [float(x) for x in np.asarray(bounds[1], dtype=float).ravel().tolist()[:n_base_params]]
            if lo_b and len(lo_b) == len(hi_b):
                fit_kwargs.append(("bounds", f"({_fmt_py(lo_b)}, {_fmt_py(hi_b)})"))

        if method and method != "trf":
            fit_kwargs.append(("method", _fmt_py(str(method))))

    sc_lines, fs_var, zw_var, sm_var = _spectral_constraints_lines(
        result, extra_imports=extra_imports
    )
    if sc_lines:
        lines.append("# Fixed reference spectra & spectral constraints")
        lines.extend(sc_lines)
        lines.append("")
    if fs_var:
        fit_kwargs.append(("fixed_spectra", fs_var))
    if zw_var:
        fit_kwargs.append(("zero_windows", zw_var))
    if sm_var:
        fit_kwargs.append(("sign_mask", sm_var))

    if constrain_esa_positive and gs_var_for_fit and not is_preview:
        gs_scale_val = _attr(result, "gs_scale", "auto")
        if gs_scale_val is not None and np.ndim(gs_scale_val) == 0:
            fit_kwargs.append(("ground_state", "gs_spec"))
            fit_kwargs.append(("gs_scale", _fmt_py(float(gs_scale_val))))
            stoich = _attr(result, "gs_stoichiometry", None)
            if stoich is not None and not np.allclose(stoich, 1.0):
                fit_kwargs.append(("gs_stoichiometry", _fmt_py(np.asarray(stoich, dtype=float).tolist())))
            fit_kwargs.append(("constrain_esa_positive", "True"))
            if em_var_for_fit:
                fit_kwargs.append(("em_spectrum", "em_spec"))
    elif not is_preview and _attr(result, "gs_source") == "supplied" and gs_var_for_fit:
        fit_kwargs.append(("ground_state", "gs_spec"))
        if em_var_for_fit:
            fit_kwargs.append(("em_spectrum", "em_spec"))
        gs_scale_val = _attr(result, "gs_scale", None)
        if gs_scale_val is not None and np.ndim(gs_scale_val) == 0:
            fit_kwargs.append(("gs_scale", _fmt_py(float(gs_scale_val))))
        stoich = _attr(result, "gs_stoichiometry", None)
        if stoich is not None and not np.allclose(stoich, 1.0):
            fit_kwargs.append(("gs_stoichiometry", _fmt_py(np.asarray(stoich, dtype=float).tolist())))
        b_method = _attr(result, "bleach_method", None)
        if b_method:
            fit_kwargs.append(("gs_method", _fmt_py(str(b_method))))

    fn_name = "pr.preview_global" if is_preview else ("pr.fit_target" if is_target else "pr.fit_global")
    lines.append("# Run kinetic analysis" if not is_preview else "# Preview kinetic model (no optimisation)")
    lines.extend(_fmt_call("result = ", fn_name, ["ds"], fit_kwargs))
    lines.append("print(result.summary())")
    lines.append("")

    # GSB / SE recovery block
    has_bleach_res = False
    if want_gsb:
        ref_imp = "from pyrate_ta.io.reference import interpolate_reference_spectrum, load_reference_spectrum"
        lines.append("# Ground-state bleach / stimulated emission recovery")
        if not gs_var_for_fit and not em_var_for_fit:
            lines.append("# Fallback: approximate ground-state spectrum from early positive delay bleach")
            lines.append("_pos_t = ds.delays > 0")
            lines.append(
                "_early_idx = int(np.argmin(np.abs(ds.delays - ds.delays[_pos_t].min()))) if np.any(_pos_t) else 0"
            )
            lines.append(f"gs_spec = np.maximum(0.0, -ds.Z[_early_idx, :, {_fmt_py(detector)}])")
            gs_var_for_fit = True

        if ref_imp not in extra_imports:
            extra_imports.append(ref_imp)

        gs_interp_expr = (
            "interpolate_reference_spectrum(ds.probe, gs_spec, result.probe) "
            "if result.probe is not None and len(gs_spec) != len(result.probe) else gs_spec"
        )
        em_interp_expr = (
            "interpolate_reference_spectrum(ds.probe, em_spec, result.probe) "
            "if result.probe is not None and len(em_spec) != len(result.probe) else em_spec"
        )
        if gs_var_for_fit:
            lines.append(f"gs_fit = {gs_interp_expr}")
        if em_var_for_fit:
            lines.append(f"em_fit = {em_interp_expr}")

        gs_scale_val = _attr(result, "gs_scale", "auto")
        em_scale_val = _attr(result, "em_scale", "auto")
        stoich = _attr(result, "gs_stoichiometry", None)
        b_method = _attr(result, "bleach_method", None) or "positivity"
        gs_kw: list[tuple[str, str]] = [
            ("gs_spectrum", "gs_fit" if gs_var_for_fit else "None"),
            ("gs_scale", _fmt_py(float(gs_scale_val)) if (gs_scale_val is not None and np.ndim(gs_scale_val) == 0) else "'auto'"),
        ]
        if stoich is not None:
            gs_kw.append(("f", _fmt_py(np.asarray(stoich, dtype=float).tolist())))
        if em_var_for_fit:
            gs_kw.append(("em_spectrum", "em_fit"))
            if em_scale_val is not None:
                em_lit = (
                    float(em_scale_val)
                    if np.ndim(em_scale_val) == 0
                    else np.asarray(em_scale_val, dtype=float).tolist()
                )
                gs_kw.append(("em_scale", _fmt_py(em_lit)))
        gs_kw.append(("probe", "result.probe"))
        gs_kw.append(("probe_unit", "(ds.units or {}).get('unitsL_ltx')"))
        gs_kw.append(("method", _fmt_py(str(b_method))))

        lines.extend(
            _fmt_call(
                "bleach = ",
                "pr.compute_absolute_spectra",
                ["result.S[:, :result.n_kinetic]"],
                gs_kw,
            )
        )
        lines.append("")
        has_bleach_res = True

    if include_plots:
        lines.append("# Visualisation")
        lines.append("pm.apply_style()")
        lines.append("species_ds = pr.plot.as_fit_dataset(result, ds)")
        lines.append("_S_raw, _taus, _tau_err, _is_fixed, _model_type = result.as_species_args()")
        if has_bleach_res:
            lines.append(
                "species_ds.plot_species_spectra(bleach.S_abs, _taus, _tau_err, _is_fixed, _model_type)"
            )
        else:
            lines.append(
                "species_ds.plot_species_spectra(_S_raw, _taus, _tau_err, _is_fixed, _model_type)"
            )
        lines.append("pr.plot_concentrations(result)")
        lines.append("pr.plot_data_fit_residuals(result, ds)")
        lines.append("plt.show()")
        lines.append("")

    # Exports section
    prefix = "" if include_exports else "# "
    out_dir_expr = repr(str(export_dir)) if export_dir else repr("exports")
    lines.append("# Export results (uncomment to write CSV/PDAT/TXT files)")
    lines.append(f"{prefix}export_dir = Path({out_dir_expr})")
    exp_kw: list[tuple[str, str]] = [("dataset", "ds")]
    if has_bleach_res:
        exp_kw.append(("recover_gsb", "True"))
        exp_kw.append(("bleach_result", "bleach"))
        if gs_var_for_fit:
            exp_kw.append(("gs_spectrum", "gs_fit"))
        if em_var_for_fit:
            exp_kw.append(("em_spectrum", "em_fit"))
    exp_lines = _fmt_call("exported = ", "result.export_results", ["export_dir"], exp_kw)
    for eline in exp_lines:
        lines.append(f"{prefix}{eline}")

    return lines


def _lda_block(
    result: Any,
    *,
    include_plots: bool,
    include_exports: bool,
    export_dir: str | Path | None,
    extra_imports: list[str],
) -> list[str]:
    """Generate solve_lda, plot, and export lines for an LDAResult."""
    lines: list[str] = []
    lda_imp = "from pyrate_ta.fit.lda import solve_lda"
    if lda_imp not in extra_imports:
        extra_imports.append(lda_imp)

    settings = _attr(result, "settings", {}) or {}
    if not isinstance(settings, dict):
        settings = {}

    tau_grid = np.asarray(result.tau_grid, dtype=float)
    n_taus = int(tau_grid.size)
    tau_range = (float(tau_grid.min()), float(tau_grid.max()))

    reg = str(getattr(result, "regulariser", "tikhonov") or "tikhonov").lower()
    alpha_method = str(getattr(result, "alpha_method", "lcurve") or "lcurve")
    alpha_opt = float(getattr(result, "alpha_opt", 1.0))

    kw: list[tuple[str, str]] = [
        ("n_taus", _fmt_py(n_taus)),
        ("tau_range", _fmt_py(tau_range)),
        ("regulariser", _fmt_py(reg)),
    ]
    if reg == "tikhonov":
        kw.append(("penalty", _fmt_py(str(getattr(result, "penalty", "d2")))))
    if alpha_method in ("manual", "fixed"):
        kw.append(("alpha", _fmt_py(alpha_opt)))
    else:
        kw.append(("alpha", "'auto'"))
        kw.append(("alpha_method", _fmt_py(alpha_method)))

    if getattr(result, "irf_fwhm", None) is not None:
        kw.append(("irf_fwhm", _fmt_py(float(result.irf_fwhm))))
    t0_val = float(getattr(result, "t0", 0.0) or 0.0)
    if t0_val != 0.0:
        kw.append(("t0", _fmt_py(t0_val)))

    det = int(settings.get("detector", 0) or 0)
    if det != 0:
        kw.append(("detector", _fmt_py(det)))

    if getattr(result, "coherent_artifact", False):
        kw.append(("coherent_artifact", "True"))
    if getattr(result, "constant_offset", False):
        kw.append(("constant_offset", "True"))
        if getattr(result, "penalise_offset", False):
            kw.append(("penalise_offset", "True"))
    svd_c = int(getattr(result, "svd_components", 0) or 0)
    if svd_c > 0:
        kw.append(("svd_components", _fmt_py(svd_c)))
    if getattr(result, "non_negative", False):
        kw.append(("non_negative", "True"))
    n_boot = int(getattr(result, "n_bootstraps", 0) or 0)
    if n_boot > 0:
        kw.append(("n_bootstraps", _fmt_py(n_boot)))
    if getattr(result, "delay_range", None) is not None:
        kw.append(("delay_range", _fmt_py(tuple(result.delay_range))))
    if getattr(result, "probe_range", None) is not None:
        kw.append(("probe_range", _fmt_py(tuple(result.probe_range))))

    if reg == "maxent":
        if getattr(result, "nef", None) is not None:
            kw.append(("nef", _fmt_py(float(result.nef))))
        if getattr(result, "maxent_prior", None) is not None:
            kw.append(("maxent_prior", _fmt_py(str(result.maxent_prior))))
        if getattr(result, "sigma", None) is not None:
            kw.append(("sigma", _fmt_py(float(result.sigma))))
        if getattr(result, "alpha_averaged", False):
            kw.append(("maxent_average", "True"))

    lines.append("# Run Lifetime Density Analysis (LDA)")
    lines.extend(_fmt_call("result = ", "solve_lda", ["ds"], kw))
    lines.append("print(result.summary())")
    lines.append("")

    if include_plots:
        lines.append("# Visualisation")
        lines.append("pm.apply_style()")
        lines.append("pr.plot.plot_lda_map(result)")
        if reg == "maxent":
            lines.append("if result.log_evidence is not None:")
            lines.append("    pr.plot.plot_evidence(result)")
        else:
            lines.append("if result.l_curve_points is not None:")
            lines.append("    pr.plot.plot_l_curve(result)")
        if getattr(result, "constant_offset", False):
            lines.append("if result.offset_spectrum is not None:")
            lines.append("    pr.plot.plot_lda_offset(result)")
        lines.append("plt.show()")
        lines.append("")

    prefix = "" if include_exports else "# "
    out_dir_expr = repr(str(export_dir)) if export_dir else repr("exports")
    lines.append("# Export LDA results (uncomment to write CSV/PDAT/TXT files)")
    lines.append(f"{prefix}export_dir = Path({out_dir_expr})")
    exp_lines = _fmt_call("exported = ", "pr.io.export_lda_results", ["result", "export_dir"], [])
    for eline in exp_lines:
        lines.append(f"{prefix}{eline}")

    return lines


def _rename_ds_var(lines: list[str], var_name: str) -> list[str]:
    out = []
    for line in lines:
        out.append(re.sub(r"^(\s*)ds(?=\s*=|\.)", rf"\1{var_name}", line))
    return out


def _joint_dataset_block(
    result: Any,
    dataset: Any = None,
    *,
    include_settings: bool = True,
) -> tuple[list[str], list[str], list[str], str, bool]:
    """Build loading/preprocessing blocks for joint fits and return ``datasets_expr``."""
    subs = list(result.datasets)
    settings = _attr(result, "settings", {}) or {}
    single_ds = dataset is not None and not isinstance(dataset, (list, tuple)) and hasattr(dataset, "to_python_script")
    if single_ds:
        ex_imp, pm_set, ds_lines = _dataset_block(
            subs[0] if subs else result,
            dataset,
            include_settings=include_settings,
        )
        return ex_imp, pm_set, ds_lines, "ds", True

    extra_imports: list[str] = []
    pm_settings_lines: list[str] = []
    all_ds_lines: list[str] = []
    ds_vars: list[str] = []
    for i, sub in enumerate(subs):
        ds_obj = dataset[i] if (isinstance(dataset, (list, tuple)) and i < len(dataset)) else None
        ex_i, pm_i, lines_i = _dataset_block(
            sub, ds_obj, include_settings=include_settings and i == 0
        )
        for imp in ex_i:
            if imp not in extra_imports:
                extra_imports.append(imp)
        if not pm_settings_lines and pm_i:
            pm_settings_lines = pm_i
        var_i = f"ds_{i + 1}"
        ds_vars.append(var_i)
        all_ds_lines.append(f"# Dataset {i + 1}: {_attr(sub, 'settings', {}).get('label', var_i)}")
        all_ds_lines.extend(_rename_ds_var(lines_i, var_i))
        all_ds_lines.append("")

    expanded = bool(settings.get("expanded_from_single_dataset", False))
    return extra_imports, pm_settings_lines, all_ds_lines, f"[{', '.join(ds_vars)}]", expanded


def _joint_fit_block(
    result: Any,
    datasets_expr: str,
    expanded_single: bool,
    *,
    include_plots: bool,
    include_exports: bool,
    export_dir: str | Path | None,
    preview: bool | None,
    extra_imports: list[str] | None = None,
) -> list[str]:
    lines: list[str] = []
    subs = list(result.datasets)
    m_ds = len(subs)
    settings = _attr(result, "settings", {}) or {}
    if not isinstance(settings, dict):
        settings = {}
    is_preview = bool(preview) if preview is not None else bool(settings.get("preview", False))

    model_type = str(_attr(result, "model_type", "Sequential"))
    spectra_mode = str(_attr(result, "spectra_mode", "independent"))
    n_components = int(_attr(result, "n_components", 0) or len(_attr(result, "taus", [])))
    taus = np.asarray(_attr(result, "taus", []), dtype=float).ravel()
    param_names = [str(p) for p in (_attr(result, "param_names", []) or [])]
    initial_params = _attr(result, "initial_params", None)
    bounds = _attr(result, "bounds", None)
    scheme_text = _attr(result, "scheme_text", None)
    scheme_key = _attr(result, "scheme_key", None)
    is_target = model_type.lower().startswith("target") or bool(scheme_text or scheme_key)

    n_lt = int(taus.size) if taus.size > 0 else sum(
        1
        for p in param_names
        if p != "t0"
        and p != "irf_fwhm"
        and not p.startswith("t0_")
        and not p.startswith("irf_fwhm_")
        and not p.startswith("eta_")
    )
    n_base_joint = sum(
        1
        for p in param_names
        if p.startswith("tau")
        or p == "t0"
        or p == "irf_fwhm"
        or p.startswith("t0_")
        or p.startswith("irf_fwhm_")
        or p.startswith("eta_")
    )
    if n_base_joint <= 0:
        n_base_joint = n_lt

    init_arr = np.asarray(initial_params, dtype=float).ravel() if initial_params is not None else np.array([], dtype=float)
    init_taus = init_arr[:n_lt] if init_arr.size >= n_lt and n_lt > 0 else taus

    if is_target:
        lines.append("# Target kinetic scheme")
        if scheme_text:
            clean_scheme = str(scheme_text).strip("\n")
            if "\n" in clean_scheme and '"""' not in clean_scheme:
                lines.append('scheme = pr.scheme_from_text("""')
                for sline in clean_scheme.splitlines():
                    lines.append(sline)
                lines.append('""".strip())')
            else:
                lines.append(f"scheme = pr.scheme_from_text({clean_scheme!r})")
            scheme_arg = "scheme"
        elif scheme_key:
            scheme_arg = repr(str(scheme_key))
        else:
            scheme_arg = "None"
        lines.append("")
    else:
        scheme_arg = None

    kw: list[tuple[str, str]] = []
    if is_target:
        kw.append(("scheme", scheme_arg or "None"))
    else:
        if not is_preview:
            kw.append(("n_components", _fmt_py(n_components)))
        kw.append(("model_type", _fmt_py(model_type)))
    kw.append(("spectra_mode", _fmt_py(spectra_mode)))

    if expanded_single and "detectors" in settings:
        kw.append(("detectors", _fmt_py(list(settings["detectors"]))))
    if init_taus.size > 0:
        kw.append(("taus", _fmt_py(init_taus.tolist())))

    labels = list(_attr(result, "labels", []) or [])
    if labels:
        kw.append(("labels", _fmt_py(labels)))

    c0_list = list(_attr(result, "c0_list", []) or [])
    if c0_list:
        c0_rows = [np.asarray(c, dtype=float).tolist() for c in c0_list]
        kw.append(("c0", _fmt_py(c0_rows)))

    t0_mode = str(_attr(result, "t0_mode", "fixed"))
    irf_mode = str(_attr(result, "irf_mode", "fixed"))
    p_name_to_idx = {p: idx for idx, p in enumerate(param_names)}

    if not is_preview:
        if t0_mode == "shared":
            kw.append(("fit_t0", "'shared'"))
        elif t0_mode == "per_dataset":
            t0_flags = [f"t0_{d + 1}" in p_name_to_idx for d in range(m_ds)]
            kw.append(("fit_t0", "True" if all(t0_flags) else _fmt_py(t0_flags)))
        if irf_mode == "shared":
            kw.append(("fit_irf", "'shared'"))
        elif irf_mode == "per_dataset":
            irf_flags = [f"irf_fwhm_{d + 1}" in p_name_to_idx for d in range(m_ds)]
            kw.append(("fit_irf", "True" if all(irf_flags) else _fmt_py(irf_flags)))

    t0s_saved = np.atleast_1d(np.asarray(_attr(result, "t0s", np.zeros(m_ds)), dtype=float))
    t0_inits: list[float] = []
    for d in range(m_ds):
        if "t0" in p_name_to_idx and p_name_to_idx["t0"] < init_arr.size:
            t0_inits.append(float(init_arr[p_name_to_idx["t0"]]))
        elif f"t0_{d + 1}" in p_name_to_idx and p_name_to_idx[f"t0_{d + 1}"] < init_arr.size:
            t0_inits.append(float(init_arr[p_name_to_idx[f"t0_{d + 1}"]]))
        else:
            t0_inits.append(float(t0s_saved[d]) if d < t0s_saved.size else 0.0)
    if any(x != 0.0 for x in t0_inits) or t0_mode != "fixed":
        kw.append(("t0", _fmt_py(t0_inits[0] if len(set(t0_inits)) == 1 else t0_inits)))

    irfs_saved = list(_attr(result, "irf_fwhms", [None] * m_ds) or [None] * m_ds)
    irf_inits: list[float | None] = []
    for d in range(m_ds):
        if "irf_fwhm" in p_name_to_idx and p_name_to_idx["irf_fwhm"] < init_arr.size:
            irf_inits.append(float(init_arr[p_name_to_idx["irf_fwhm"]]))
        elif f"irf_fwhm_{d + 1}" in p_name_to_idx and p_name_to_idx[f"irf_fwhm_{d + 1}"] < init_arr.size:
            irf_inits.append(float(init_arr[p_name_to_idx[f"irf_fwhm_{d + 1}"]]))
        else:
            irf_inits.append(None if irfs_saved[d] is None else float(irfs_saved[d]))
    if any(x is not None for x in irf_inits):
        kw.append(("irf_fwhm", _fmt_py(irf_inits[0] if len(set(irf_inits)) == 1 else irf_inits)))

    ca_flags = [int(_attr(sub, "n_artifact", 0) or 0) > 0 for sub in subs]
    if any(ca_flags):
        kw.append(("coherent_artifact", "True" if all(ca_flags) else _fmt_py(ca_flags)))

    use_w = bool(settings.get("use_weights", False))
    kw.append(("use_weights", _fmt_py(use_w)))
    bal = settings.get("balance", "auto")
    if bal != "auto":
        kw.append(("balance", _fmt_py(str(bal))))
    eq_w = bool(_attr(result, "equalize_dataset_weights", True))
    if not eq_w:
        kw.append(("equalize_dataset_weights", "False"))

    t_mins = [_attr(sub, "t_min", None) for sub in subs]
    if any(x is not None for x in t_mins):
        kw.append(("t_min", _fmt_py(t_mins)))
    d_ranges = [_attr(sub, "delay_range", None) for sub in subs]
    if any(x is not None for x in d_ranges):
        kw.append(("delay_range", _fmt_py([tuple(r) if r is not None else None for r in d_ranges])))
    p_ranges = [_attr(sub, "probe_range", None) for sub in subs]
    if any(x is not None for x in p_ranges):
        kw.append(("probe_range", _fmt_py([tuple(r) if r is not None else None for r in p_ranges])))

    if spectra_mode == "shared":
        etas_saved = _attr(result, "etas", None)
        eta_inits: list[float] = []
        for d in range(m_ds):
            if f"eta_{d + 1}" in p_name_to_idx and p_name_to_idx[f"eta_{d + 1}"] < init_arr.size:
                eta_inits.append(float(init_arr[p_name_to_idx[f"eta_{d + 1}"]]))
            elif etas_saved is not None and d < len(etas_saved):
                eta_inits.append(float(etas_saved[d]))
            else:
                eta_inits.append(1.0)
        kw.append(("etas", _fmt_py(eta_inits)))
        eta_fix = _attr(result, "eta_is_fixed", None)
        if eta_fix is not None:
            ef_list = [bool(x) for x in np.asarray(eta_fix, dtype=bool).tolist()]
            if ef_list != [True] + [False] * (m_ds - 1):
                kw.append(("eta_fixed", _fmt_py(ef_list)))

    if not is_preview:
        lt_fixed = [bool(x) for x in np.asarray(_attr(result, "is_fixed", np.zeros(n_lt, bool)), dtype=bool).tolist()]
        if any(lt_fixed):
            lt_names = [param_names[i] for i, fx in enumerate(lt_fixed) if fx and i < len(param_names)]
            kw.append(("fixed", _fmt_py(lt_names)))
        if bounds is not None and len(bounds) == 2:
            lo_b = [float(x) for x in np.asarray(bounds[0], dtype=float).ravel().tolist()[:n_base_joint]]
            hi_b = [float(x) for x in np.asarray(bounds[1], dtype=float).ravel().tolist()[:n_base_joint]]
            if lo_b and len(lo_b) == len(hi_b):
                kw.append(("bounds", f"({_fmt_py(lo_b)}, {_fmt_py(hi_b)})"))
        report_obj = _attr(result, "report", None)
        method = report_obj.get("method") if isinstance(report_obj, dict) else getattr(report_obj, "method", None)
        if method and method != "trf":
            kw.append(("method", _fmt_py(str(method))))

    imp_sink = extra_imports if extra_imports is not None else []
    fit_datasets_arg = datasets_expr
    if spectra_mode == "shared":
        sc_lines, fs_var, zw_var, sm_var = _spectral_constraints_lines(
            result, extra_imports=imp_sink
        )
        if sc_lines:
            lines.append("# Fixed reference spectra & spectral constraints")
            lines.extend(sc_lines)
            lines.append("")
        if fs_var:
            kw.append(("fixed_spectra", fs_var))
        if zw_var:
            kw.append(("zero_windows", zw_var))
        if sm_var:
            kw.append(("sign_mask", sm_var))
    else:
        per_ds_sc = [
            _spectral_constraints_lines(sub, prefix=f"_ds{d + 1}", extra_imports=imp_sink)
            for d, sub in enumerate(subs)
        ]
        if any(sc_l for sc_l, *_ in per_ds_sc):
            lines.append("# Per-dataset fixed reference spectra & spectral constraints")
            for sc_l, *_ in per_ds_sc:
                lines.extend(sc_l)
            spec_items: list[str] = []
            det_list = list(settings.get("detectors") or [])
            for d in range(m_ds):
                if expanded_single:
                    ds_v = "ds"
                elif m_ds > 1:
                    ds_v = f"ds_{d + 1}"
                elif datasets_expr == "ds":
                    ds_v = "ds"
                else:
                    ds_v = f"{datasets_expr}[{d}]"
                _, fs_v, zw_v, sm_v = per_ds_sc[d]
                sp_kw: list[str] = []
                if expanded_single and d < len(det_list):
                    sp_kw.append(f"detector={_fmt_py(int(det_list[d]))}")
                if fs_v:
                    sp_kw.append(f"fixed_spectra={fs_v}")
                if zw_v:
                    sp_kw.append(f"zero_windows={zw_v}")
                if sm_v:
                    sp_kw.append(f"sign_mask={sm_v}")
                if sp_kw:
                    spec_items.append(f"    pr.JointDatasetSpec({ds_v}, {', '.join(sp_kw)}),")
                else:
                    spec_items.append(f"    pr.JointDatasetSpec({ds_v}),")
            lines.append("joint_specs = [")
            lines.extend(spec_items)
            lines.append("]")
            lines.append("")
            fit_datasets_arg = "joint_specs"

    fn_name = (
        "pr.preview_global_joint"
        if is_preview
        else ("pr.fit_target_joint" if is_target else "pr.fit_global_joint")
    )
    lines.append("# Run joint multi-dataset kinetic analysis")
    lines.extend(_fmt_call("result = ", fn_name, [fit_datasets_arg], kw))
    lines.append("print(result.summary())")
    lines.append("")

    if include_plots:
        lines.append("# Visualisation")
        lines.append("pm.apply_style()")
        if spectra_mode == "shared":
            lines.append("ref_ds = ds if not isinstance(" + datasets_expr + ", list) else " + datasets_expr + "[0]")
            lines.append("species_ds = pr.plot.as_fit_dataset(result[0], ref_ds)")
            lines.append("species_ds.plot_species_spectra(*result.as_species_args())")
            lines.append("pr.plot_concentrations(result[0])")
        else:
            lines.append(
                f"pr.plot_joint_spectra(result, datasets={datasets_expr}, layout=\"horizontal\")"
            )
            lines.append("for sub in result:")
            lines.append("    pr.plot_concentrations(sub)")
        lines.append("plt.show()")
        lines.append("")

    prefix = "" if include_exports else "# "
    out_dir_expr = repr(str(export_dir)) if export_dir else repr("exports")
    lines.append("# Export joint results (uncomment to write CSV/PDAT/TXT files)")
    lines.append(f"{prefix}export_dir = Path({out_dir_expr})")
    spec_lines = _fmt_call(
        "spectra_path = ",
        "result.export_spectra",
        ['export_dir / "joint_spectra.csv"'],
        [("datasets", datasets_expr)],
    )
    for sline in spec_lines:
        lines.append(f"{prefix}{sline}")
    exp_lines = _fmt_call("exported = ", "result.export_results", ["export_dir"], [("datasets", datasets_expr)])
    for eline in exp_lines:
        lines.append(f"{prefix}{eline}")
    return lines


def to_python_script(
    result: Any,
    dataset: Any = None,
    *,
    include_settings: bool = True,
    include_plots: bool = True,
    include_exports: bool = False,
    export_dir: str | Path | None = None,
    recover_gsb: bool | None = None,
    preview: bool | None = None,
) -> str:
    """Generate a standalone, executable Python script reproducing a PyRATE-TA analysis.

    Parameters
    ----------
    result : KineticFit, LoadedFit, or LDAResult
        The fit or LDA result to reproduce.
    dataset : pymorgan.Dataset1D, optional
        Dataset carrying loader/preprocessing history and any steady-state
        reference spectrum paths (``gs_path`` / ``em_path``). When omitted, a
        ``pm.load_1D(...)`` call is generated from ``result.source``.
    include_settings : bool, default True
        Emit non-default ``pm.update_settings(...)`` and ``pr.update_settings(...)``
        calls so numerical tolerances and plot styling match the session.
    include_plots : bool, default True
        Include matplotlib figures and ``plt.show()``.
    include_exports : bool, default False
        When ``False`` (default), export calls are emitted commented out so
        running the script does not overwrite files unintentionally.
    export_dir : str or Path, optional
        Directory argument for the export section (defaults to ``"exports"``).
    recover_gsb : bool, optional
        Override whether GSB/SE recovery (``compute_absolute_spectra``) is
        included for discrete fits. Defaults to automatic detection from the
        result and dataset.
    preview : bool, optional
        Override whether a discrete result emits ``preview_global(...)`` instead
        of an optimised fit. Defaults to ``bool(result.settings.get("preview"))``.

    Returns
    -------
    str
        Standalone Python source code.
    """
    if result is None:
        raise TypeError("to_python_script() requires a KineticFit, LoadedFit, or LDAResult")

    is_lda = _is_lda(result)
    is_joint = _is_joint(result)
    is_fit = hasattr(result, "taus") and hasattr(result, "S")
    if not is_lda and not is_fit and not is_joint:
        raise TypeError(
            f"Unsupported result type {type(result).__name__}; expected KineticFit, LoadedFit, "
            "JointGlobalFit, LoadedJointFit, or LDAResult"
        )

    from .. import __version__

    if is_joint:
        extra_imports, pm_settings_lines, ds_lines, datasets_expr, expanded_single = (
            _joint_dataset_block(result, dataset, include_settings=include_settings)
        )
        analysis_lines = _joint_fit_block(
            result,
            datasets_expr,
            expanded_single,
            include_plots=include_plots,
            include_exports=include_exports,
            export_dir=export_dir,
            preview=preview,
            extra_imports=extra_imports,
        )
    else:
        extra_imports, pm_settings_lines, ds_lines = _dataset_block(
            result, dataset, include_settings=include_settings
        )

        if is_lda:
            analysis_lines = _lda_block(
                result,
                include_plots=include_plots,
                include_exports=include_exports,
                export_dir=export_dir,
                extra_imports=extra_imports,
            )
        else:
            analysis_lines = _discrete_fit_block(
                result,
                dataset,
                include_plots=include_plots,
                include_exports=include_exports,
                export_dir=export_dir,
                recover_gsb=recover_gsb,
                preview=preview,
                extra_imports=extra_imports,
            )

    # Assemble body blocks to check whether numpy is referenced anywhere
    pr_settings_lines: list[str] = []
    if include_settings:
        pr_diffs = _pyrate_settings_overrides(result)
        if pr_diffs:
            pr_settings_lines.append("# PyRATE-TA settings overrides")
            if len(pr_diffs) <= 3:
                kv = ", ".join(f"{k}={_fmt_py(v)}" for k, v in pr_diffs.items())
                pr_settings_lines.append(f"pr.update_settings({kv})")
            else:
                pr_settings_lines.append("pr.update_settings(")
                for k, v in pr_diffs.items():
                    pr_settings_lines.append(f"    {k}={_fmt_py(v)},")
                pr_settings_lines.append(")")

    all_body_text = "\n".join(pm_settings_lines + pr_settings_lines + ds_lines + analysis_lines)
    need_np = "np." in all_body_text

    # Header & imports
    out: list[str] = [
        "#!/usr/bin/env python3",
        f"# Auto-generated by PyRATE-TA {__version__}",
        "",
        "from pathlib import Path",
        "",
    ]
    if include_plots:
        out.append("import matplotlib.pyplot as plt")
    if need_np:
        out.append("import numpy as np")
    out.append("import pymorgan as pm")
    out.append("import pyrate_ta as pr")
    for imp in extra_imports:
        out.append(imp)
    out.append("")

    if pm_settings_lines:
        out.extend(pm_settings_lines)
        out.append("")
    if pr_settings_lines:
        out.extend(pr_settings_lines)
        out.append("")

    out.extend(ds_lines)
    if out[-1] != "":
        out.append("")
    out.extend(analysis_lines)
    if out[-1] != "":
        out.append("")

    return "\n".join(out)


def export_python_script(
    result: Any,
    path: str | Path,
    dataset: Any = None,
    **kwargs: Any,
) -> Path:
    """Write :func:`to_python_script` output to a ``.py`` file and return its path."""
    out_path = Path(path)
    if out_path.suffix.lower() != ".py":
        out_path = out_path.with_suffix(".py")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = to_python_script(result, dataset=dataset, **kwargs)
    out_path.write_text(text, encoding="utf-8")
    return out_path
