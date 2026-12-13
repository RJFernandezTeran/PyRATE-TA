"""Tests for standalone reproducible Python script generation and execution."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pymorgan as pm

import pyrate_ta as pr
from pyrate_ta.fit.lda import solve_lda
from pyrate_ta.io.lda_session import load_lda, save_lda
from pyrate_ta.io.reference import interpolate_reference_spectrum, load_reference_spectrum


def _make_pdat_file(
    tmp_path: Path,
    name: str = "sample.pdat",
    *,
    model_type: str = "Sequential",
    taus=(4.0, 120.0),
    t0: float = 0.0,
    irf_fwhm: float = 0.25,
    noise_std: float = 0.0,
):
    t = np.concatenate([np.linspace(-1.5, -0.2, 8), np.linspace(-0.1, 0.4, 8), np.geomspace(0.5, 800.0, 45)])
    probe = np.linspace(450.0, 650.0, 32)
    units = {
        "unitsT_lbl": "Delay",
        "unitsT_ltx": "ps",
        "unitsL_lbl": "Wavelength",
        "unitsL_ltx": "nm",
        "unitsZ_lbl": r"$\Delta$A",
        "unitsZ_ltx": "mOD",
    }
    model = pr.make_model(model_type, len(taus), t0=t0, irf_fwhm=irf_fwhm)
    C = model.concentrations(t, taus=list(taus))

    gs = np.exp(-0.5 * ((probe - 520.0) / 18.0) ** 2)
    em = np.exp(-0.5 * ((probe - 590.0) / 22.0) ** 2)
    s1 = 0.9 * np.exp(-0.5 * ((probe - 485.0) / 18.0) ** 2) - 0.5 * gs
    cols = [s1]
    if len(taus) >= 2:
        s2 = 0.5 * np.exp(-0.5 * ((probe - 555.0) / 22.0) ** 2) - 0.5 * gs - 0.3 * em
        cols.append(s2)
    S = np.column_stack(cols)
    D = C @ S.T
    if noise_std > 0:
        rng = np.random.default_rng(11)
        D = D + rng.normal(0.0, noise_std, size=D.shape)

    ds_tmp = pm.Dataset1D(D[:, :, None], t, probe, units)
    pdat_path = tmp_path / name
    pm.export_pdat(ds_tmp, pdat_path)
    ds = pm.load_1D(str(pdat_path), data_type="PDAT")
    return ds, pdat_path, gs, em


def _exec_script(script: str) -> dict:
    ast.parse(script)
    ns: dict = {}
    try:
        with patch("matplotlib.pyplot.show"):
            exec(compile(script, "<exported_script>", "exec"), ns)
    finally:
        plt.close("all")
    return ns


def test_sequential_global_fit_with_pymorgan_pipeline_and_gsb_roundtrip(tmp_path):
    """Sequential GlobalFit + PyMORGAN preprocessing + GSB/SE ref paths + exports execute end-to-end."""
    ds, _, gs_arr, em_arr = _make_pdat_file(tmp_path, "seq_fit.pdat", t0=0.05)
    raw_probe = ds.probe.copy()
    ds.background_correct(tmin=-1.5, tmax=-0.3)
    ds.mask_probe_regions([(515.0, 522.0)])

    gs_csv = tmp_path / "gs_abs.csv"
    gs_csv.write_text(
        "Wavelength,Abs\n" + "\n".join(f"{x:.2f},{y:.6f}" for x, y in zip(raw_probe, gs_arr, strict=True))
    )
    em_csv = tmp_path / "em_ref.csv"
    em_csv.write_text(
        "Wavelength,Em\n" + "\n".join(f"{x:.2f},{y:.6f}" for x, y in zip(raw_probe, em_arr, strict=True))
    )
    x_gs, y_gs = load_reference_spectrum(gs_csv)
    ds.gs_spectrum = interpolate_reference_spectrum(x_gs, y_gs, ds.probe)
    ds.gs_raw = (x_gs, y_gs)
    ds.gs_filename = gs_csv.name
    ds.gs_path = str(gs_csv)

    x_em, y_em = load_reference_spectrum(em_csv)
    ds.em_spectrum = interpolate_reference_spectrum(x_em, y_em, ds.probe)
    ds.em_raw = (x_em, y_em)
    ds.em_filename = em_csv.name
    ds.em_path = str(em_csv)

    fit = pr.fit_global(
        ds,
        taus=[2.5, 90.0],
        fit_t0=True,
        t0=0.02,
        irf_fwhm=0.25,
        coherent_artifact=True,
        model_type="Sequential",
        ground_state=ds.gs_spectrum,
        em_spectrum=ds.em_spectrum,
    )

    commented = fit.to_python_script(ds, recover_gsb=True, include_exports=False)
    ast.parse(commented)
    assert "# export_dir =" in commented
    assert "# exported =" in commented
    assert "ds.background_correct(" in commented
    assert "ds.mask_probe_regions(" in commented

    out_dir = tmp_path / "script_exports"
    script_path = fit.export_script(
        tmp_path / "run_seq.py",
        ds,
        recover_gsb=True,
        include_exports=True,
        export_dir=out_dir,
    )
    assert script_path.exists()
    ns = _exec_script(script_path.read_text(encoding="utf-8"))

    assert np.allclose(ns["result"].taus, fit.taus, rtol=1e-2)
    assert np.allclose(ns["bleach"].S_abs, fit.S_abs, rtol=1e-2, atol=1e-4)
    assert ns["exported"].spectra.exists()
    assert ns["exported"].concentrations.exists()


def test_target_fit_custom_scheme_fixed_bounds_and_infit_gsb(tmp_path):
    """TargetFit with multiline scheme_text, fixed params, bounds, and constrain_esa_positive."""
    ds, _, gs_arr, _ = _make_pdat_file(tmp_path, "target_fit.pdat", taus=(4.0, 100.0))
    gs_csv = tmp_path / "gs_target.csv"
    gs_csv.write_text(
        "Wavelength,Abs\n" + "\n".join(f"{x:.2f},{y:.6f}" for x, y in zip(ds.probe, gs_arr, strict=True))
    )
    ds.gs_spectrum = gs_arr
    ds.gs_path = str(gs_csv)
    ds.gs_filename = gs_csv.name

    scheme = pr.scheme_from_text("A -> B : k1\nB -> : k2")
    fit = pr.fit_target(
        ds,
        scheme=scheme,
        taus=[4.0, 75.0],
        irf_fwhm=0.25,
        fixed=[True, False],
        bounds=([3.0, 10.0], [5.0, 300.0]),
        ground_state=gs_arr,
        gs_scale=0.5,
        constrain_esa_positive=True,
    )

    script = pr.to_python_script(fit, dataset=ds, include_plots=False)
    assert "pr.scheme_from_text" in script
    assert "constrain_esa_positive=True" in script
    ns = _exec_script(script)

    res2 = ns["result"]
    assert np.allclose(res2.taus, fit.taus, rtol=1e-2)
    assert np.array_equal(res2.is_fixed, fit.is_fixed)
    assert res2.S_abs is not None
    assert float(np.min(res2.S_abs)) >= -1e-6


def test_parallel_inf_loaded_fit_and_preview_roundtrip(tmp_path):
    """Parallel fit with np.inf offset, reopened .prfit LoadedFit, and preview_global execute."""
    ds, _, _, _ = _make_pdat_file(
        tmp_path, "parallel_inf.pdat", model_type="Parallel", taus=(5.0, np.inf)
    )
    fit = pr.fit_global(
        ds,
        taus=[3.0, np.inf],
        fixed=[False, True],
        irf_fwhm=0.25,
        model_type="Parallel",
    )
    sess = pr.save_fit(tmp_path / "parallel_inf.prfit", fit)
    loaded = pr.load_fit(sess)

    script = loaded.to_python_script(include_plots=False)
    assert "np.inf" in script
    ns = _exec_script(script)
    assert np.isinf(ns["result"].taus[1])
    assert np.isclose(ns["result"].taus[0], fit.taus[0], rtol=1e-2)

    prev = pr.preview_global(ds, taus=[5.0, 120.0], irf_fwhm=0.25, model_type="Sequential")
    prev_script = prev.to_python_script(ds, include_plots=False)
    assert "pr.preview_global" in prev_script
    ns_prev = _exec_script(prev_script)
    assert np.allclose(ns_prev["result"].taus, prev.taus)


def test_lda_tikhonov_maxent_and_loaded_prlda_roundtrip(tmp_path):
    """Tikhonov + constant_offset, reopened .prlda, and MaxEnt LDA scripts reproduce S_map."""
    ds, _, _, _ = _make_pdat_file(tmp_path, "lda_data.pdat", taus=(5.0, 120.0), noise_std=0.005)

    tik = solve_lda(
        ds,
        n_taus=18,
        tau_range=(0.5, 400.0),
        irf_fwhm=0.25,
        constant_offset=True,
        regulariser="tikhonov",
    )
    tik_script = tik.to_python_script(ds, include_plots=True)
    ns_tik = _exec_script(tik_script)
    assert np.allclose(ns_tik["result"].S_map, tik.S_map, rtol=1e-3, atol=1e-5)

    prlda = save_lda(tmp_path / "tik.prlda", tik)
    loaded_tik = load_lda(prlda)
    ns_loaded = _exec_script(loaded_tik.to_python_script(include_plots=False))
    assert np.allclose(ns_loaded["result"].S_map, tik.S_map, rtol=1e-3, atol=1e-5)

    me = solve_lda(
        ds,
        n_taus=24,
        tau_range=(0.5, 400.0),
        irf_fwhm=0.25,
        regulariser="maxent",
        nef=2.0,
        sigma=0.005,
        alpha_method="chi2",
    )
    out_dir = tmp_path / "me_exports"
    me_script = me.to_python_script(ds, include_plots=False, include_exports=True, export_dir=out_dir)
    ns_me = _exec_script(me_script)
    assert np.allclose(ns_me["result"].S_map, me.S_map, rtol=1e-2, atol=1e-4)
    assert np.isclose(ns_me["result"].alpha_opt, me.alpha_opt, rtol=1e-2)
    assert len(list(out_dir.glob("*"))) >= 3
