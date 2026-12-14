"""Tests for Feature 3: Fixed/known reference spectra, probe warps & spectral constraints."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pymorgan as pm
import pytest
from scipy.linalg import lstsq as sp_lstsq

import pyrate_ta as pr


def _gaussian(x: np.ndarray, center: float, width: float, amp: float = 1.0) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - center) / width) ** 2)


def _dense_kronecker_solve(
    C: np.ndarray,
    D: np.ndarray,
    w: np.ndarray | None,
    *,
    fixed_cols: dict[int, np.ndarray] | None = None,
    shape_cols: dict[int, np.ndarray] | None = None,
    zero_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Reference brute-force Kronecker solve for small test matrices."""
    Nd, Nc = C.shape
    Np = D.shape[1]
    fixed_cols = fixed_cols or {}
    shape_cols = shape_cols or {}

    D_rem = D.copy()
    S_out = np.zeros((Np, Nc), dtype=float)
    for k, vec in fixed_cols.items():
        S_out[:, k] = vec
        D_rem -= np.outer(C[:, k], vec)

    # Build unknown vector: [gamma_k for k in shape_cols, then S[p, j] for free (p, j) not zeroed]
    shape_keys = sorted(shape_cols.keys())
    free_keys = [k for k in range(Nc) if k not in fixed_cols and k not in shape_cols]

    free_vars: list[tuple[int, int]] = []
    for p in range(Np):
        for j in free_keys:
            if zero_mask is not None and zero_mask[p, j]:
                continue
            free_vars.append((p, j))

    n_unk = len(shape_keys) + len(free_vars)
    A = np.zeros((Nd * Np, n_unk), dtype=float)
    b = np.zeros(Nd * Np, dtype=float)

    if w is None:
        W = np.ones((Nd, Np), dtype=float)
    else:
        w_arr = np.asarray(w, dtype=float)
        if w_arr.ndim == 1:
            w_arr = w_arr[:, None]
        W = np.broadcast_to(w_arr, (Nd, Np))
    for p in range(Np):
        r0, r1 = p * Nd, (p + 1) * Nd
        b[r0:r1] = W[:, p] * D_rem[:, p]
        for gi, k in enumerate(shape_keys):
            A[r0:r1, gi] = W[:, p] * C[:, k] * shape_cols[k][p]

    for fi, (p, j) in enumerate(free_vars):
        r0, r1 = p * Nd, (p + 1) * Nd
        A[r0:r1, len(shape_keys) + fi] = W[:, p] * C[:, j]

    sol, _, _, _ = sp_lstsq(A, b, lapack_driver="gelsd")
    for gi, k in enumerate(shape_keys):
        S_out[:, k] = sol[gi] * shape_cols[k]
    for fi, (p, j) in enumerate(free_vars):
        S_out[p, j] = sol[len(shape_keys) + fi]
    return S_out


# --------------------------------------------------------------------------- #
#                 1. Schur-complement exactness (Paths A & B)                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("weight_mode", ["none", "delay", "per_pixel"])
@pytest.mark.parametrize("n_free_mode", ["mixed", "all_pinned"])
def test_schur_complement_matches_dense_kronecker(weight_mode: str, n_free_mode: str):
    rng = np.random.default_rng(123)
    Nd, Np = 18, 12
    t = np.linspace(0.0, 20.0, Nd)
    probe = np.linspace(450.0, 650.0, Np)

    C = np.column_stack(
        [
            np.exp(-t / 1.5),
            1.0 - np.exp(-t / 1.5) - 0.5 * (1.0 - np.exp(-t / 7.0)),
            1.0 - np.exp(-t / 7.0),
        ]
    )
    r0 = _gaussian(probe, 500.0, 25.0)
    r1 = _gaussian(probe, 550.0, 30.0) - 0.4 * _gaussian(probe, 480.0, 15.0)
    r2 = _gaussian(probe, 600.0, 20.0)
    S_true = np.column_stack([1.25 * r0, 0.85 * r1, 1.4 * r2])
    D = C @ S_true.T + 0.02 * rng.standard_normal((Nd, Np))

    if weight_mode == "none":
        w = None
    elif weight_mode == "delay":
        w = np.linspace(0.5, 2.0, Nd)
    else:
        w = rng.uniform(0.4, 2.5, size=(Nd, Np))

    if n_free_mode == "all_pinned":
        fs = {
            0: pr.ReferenceSpectrumSpec(r0, scale=1.25, probe=probe),
            1: pr.ReferenceSpectrumSpec(r1, scale="free", probe=probe),
            2: pr.ReferenceSpectrumSpec(r2, scale="free", probe=probe),
        }
        zw = None
        S_dense = _dense_kronecker_solve(
            C, D, w, fixed_cols={0: 1.25 * r0}, shape_cols={1: r1, 2: r2}
        )
        expected_n_amps = 2  # 0 fixed + 1 + 1 shape-pinned
    else:
        fs = {
            0: pr.ReferenceSpectrumSpec(r0, scale=1.25, probe=probe),
            1: pr.ReferenceSpectrumSpec(r1, scale="free", probe=probe),
        }
        zw = {2: [(450.0, 510.0)]}
        zw_mask = np.zeros((Np, 3), dtype=bool)
        zw_mask[:, 2] = (probe >= 450.0) & (probe <= 510.0)
        S_dense = _dense_kronecker_solve(
            C,
            D,
            w,
            fixed_cols={0: 1.25 * r0},
            shape_cols={1: r1},
            zero_mask=zw_mask,
        )
        expected_n_amps = 1 + int(np.count_nonzero(~zw_mask[:, 2]))

    rc = pr.fit.resolve_spectral_constraints(
        species_labels=["A", "B", "C"],
        target_probe=probe,
        fixed_spectra=fs,
        zero_windows=zw,
    )
    res = pr.fit.solve_amplitudes_general(C, D, w, constraints=rc, compute_cov=True)
    np.testing.assert_allclose(res.S, S_dense, rtol=1e-10, atol=1e-11)
    assert res.n_amplitudes == expected_n_amps
    assert np.isfinite(res.gamma_err[1])
    assert np.isnan(res.gamma_err[0])


def test_schur_handles_non_negative_scale_and_dead_columns():
    Nd, Np = 15, 10
    t = np.linspace(0.0, 10.0, Nd)
    probe = np.linspace(400.0, 600.0, Np)
    C = np.column_stack([np.exp(-t / 2.0), np.zeros(Nd), 1.0 - np.exp(-t / 2.0)])
    r_neg = _gaussian(probe, 500.0, 20.0)
    S_true = np.column_stack([_gaussian(probe, 450.0, 20.0), np.zeros(Np), -0.9 * r_neg])
    D = C @ S_true.T

    rc = pr.fit.resolve_spectral_constraints(
        species_labels=["A", "B", "C"],
        target_probe=probe,
        fixed_spectra={
            1: pr.ReferenceSpectrumSpec(r_neg, scale="free", probe=probe),
            2: pr.ReferenceSpectrumSpec(r_neg, scale="non_negative", probe=probe),
        },
    )
    res = pr.fit.solve_amplitudes_general(C, D, constraints=rc, compute_cov=True)
    assert res.gamma[1] == 0.0
    assert res.gamma[2] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(res.gamma_err[2])


# --------------------------------------------------------------------------- #
#       2. Path C (sign_mask + GSBConstraint) & difference vs absorption      #
# --------------------------------------------------------------------------- #
def test_difference_preserves_negative_bleach_and_absorption_subtracts_gsb():
    t = np.linspace(-0.5, 40.0, 50)
    probe = np.linspace(420.0, 650.0, 60)

    gs = _gaussian(probe, 470.0, 18.0, amp=1.0)
    esa_a = _gaussian(probe, 540.0, 25.0, amp=1.2)
    esa_b = _gaussian(probe, 590.0, 22.0, amp=0.9)
    alpha_true = 0.65

    s_a_diff = esa_a - alpha_true * gs
    s_b_diff = esa_b - alpha_true * gs  # has negative GSB dip around 470 nm!

    C = np.column_stack([np.exp(-np.maximum(t, 0) / 3.0), 1.0 - np.exp(-np.maximum(t, 0) / 3.0)])
    C[t < 0] = 0.0
    D = C @ np.column_stack([s_a_diff, s_b_diff]).T
    ds = pm.Dataset1D(D[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})

    # 2a. kind="difference" preserves negative GSB feature (clip_non_negative defaults False)
    fit_diff = pr.fit_global(
        ds,
        n_components=2,
        model_type="Sequential",
        taus=[2.0, np.inf],
        fixed_spectra={"B": pr.ReferenceSpectrumSpec((probe, s_b_diff), scale="free")},
    )
    assert np.min(fit_diff.S[:, 1]) < -0.3
    assert fit_diff.taus[0] == pytest.approx(3.0, rel=1e-3)
    assert fit_diff.fixed_spectra_info[1]["scale"] == pytest.approx(1.0, rel=1e-3)

    # 2b. kind="absorption" + constrain_esa_positive=True subtracts alpha * gs from B
    fit_abs = pr.fit_global(
        ds,
        n_components=2,
        model_type="Sequential",
        taus=[2.0, np.inf],
        ground_state=gs,
        gs_scale=alpha_true,
        constrain_esa_positive=True,
        fixed_spectra={"B": pr.ReferenceSpectrumSpec((probe, esa_b), scale="free", kind="absorption")},
    )
    assert fit_abs.taus[0] == pytest.approx(3.0, rel=1e-3)
    assert fit_abs.fixed_spectra_info[1]["scale"] == pytest.approx(1.0, rel=1e-3)
    np.testing.assert_allclose(fit_abs.S[:, 0], s_a_diff, atol=1e-2)
    np.testing.assert_allclose(fit_abs.S[:, 1], s_b_diff, atol=1e-2)
    assert np.min(fit_abs.S_abs[:, 0]) >= -1e-10


# --------------------------------------------------------------------------- #
#                 3. Linear & Non-Linear Probe-Axis Warping                   #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("warp_mode", "probe_range", "true_coeffs"),
    [
        ("constant", (430.0, 640.0), (2.3,)),
        ("reciprocal", (1900.0, 2100.0), (2.4,)),
        ("linear", (430.0, 640.0), (2.0, -1.8)),
        ("quadratic", (430.0, 640.0), (1.8, -1.5, 1.2)),
    ],
)
def test_probe_axis_warp_recovery(warp_mode: str, probe_range: tuple[float, float], true_coeffs: tuple[float, ...]):
    t = np.linspace(0.0, 40.0, 55)
    probe = np.linspace(probe_range[0], probe_range[1], 75)
    p_lo, p_hi = probe_range
    x_raw = np.linspace(p_lo - 40.0, p_hi + 40.0, 401)
    span = p_hi - p_lo

    def _ref_fn(x: np.ndarray) -> np.ndarray:
        c1 = p_lo + 0.32 * span
        c2 = p_lo + 0.72 * span
        w = 0.06 * span
        return _gaussian(x, c1, w) + 0.7 * _gaussian(x, c2, 0.8 * w)

    y_raw = _ref_fn(x_raw)
    x_ref_true = pr.fit.warp_probe_coordinates(probe, warp_mode, true_coeffs)
    s_b_true = 1.6 * _ref_fn(x_ref_true)
    s_a_true = _gaussian(probe, p_lo + 0.50 * span, 0.09 * span)

    C = np.column_stack([np.exp(-t / 4.5), 1.0 - np.exp(-t / 4.5)])
    D = C @ np.column_stack([s_a_true, s_b_true]).T
    ds = pm.Dataset1D(D[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})

    fit = pr.fit_global(
        ds,
        n_components=2,
        model_type="Sequential",
        taus=[2.5, np.inf],
        fixed_spectra={
            "B": pr.ReferenceSpectrumSpec(
                (x_raw, y_raw),
                scale="free",
                warp_mode=warp_mode,
                fit_shift=True,
                label="warped_ref",
            )
        },
    )
    assert fit.converged
    assert fit.taus[0] == pytest.approx(4.5, rel=1e-3)
    info = fit.fixed_spectra_info[1]
    assert info["scale"] == pytest.approx(1.6, rel=5e-3)
    np.testing.assert_allclose(info["shift_coeffs"], true_coeffs, atol=5e-2)
    # Zero derivative leakage into unconstrained species A
    np.testing.assert_allclose(fit.S[:, 0], s_a_true, atol=5e-3)


def test_shared_warp_with_gsb_and_coherent_artifact_joint():
    t = np.linspace(-1.0, 30.0, 55)
    probe = np.linspace(450.0, 650.0, 60)
    x_raw = np.linspace(400.0, 700.0, 350)

    def _ref_b(x):
        return _gaussian(x, 510.0, 14.0)

    def _ref_c(x):
        return _gaussian(x, 600.0, 16.0)

    def _gs(x):
        return _gaussian(x, 480.0, 12.0)

    shift_true = 2.1
    gs_raw_y = _gs(x_raw)
    s_b_esa = 1.4 * _ref_b(probe - shift_true)
    s_c_esa = 1.1 * _ref_c(probe - shift_true)
    gs_shifted = _gs(probe - shift_true)
    alpha = 0.5
    s_b_diff = s_b_esa - alpha * gs_shifted
    s_c_diff = s_c_esa - alpha * gs_shifted
    s_a_diff = _gaussian(probe, 555.0, 18.0) - alpha * gs_shifted

    m_seq = pr.SequentialModel(3, t0=0.0, irf_fwhm=0.25, coherent_artifact=True)
    C_full = m_seq.concentrations(t, taus=[2.5, 8.0, np.inf])
    S_art = np.column_stack(
        [
            0.2 * _gaussian(probe, 540.0, 25.0),
            -0.1 * _gaussian(probe, 520.0, 20.0),
            0.05 * _gaussian(probe, 570.0, 20.0),
        ]
    )
    S_full = np.column_stack([s_a_diff, s_b_diff, s_c_diff, S_art])
    D1 = C_full @ S_full.T
    D2 = 0.7 * (C_full[:, :3] @ np.column_stack([s_a_diff, s_b_diff, s_c_diff]).T)

    ds1 = pm.Dataset1D(D1[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    ds1.gs_raw = (x_raw, gs_raw_y)
    ds2 = pm.Dataset1D(D2[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    ds2.gs_raw = (x_raw, gs_raw_y)

    jfit = pr.fit_global_joint(
        [ds1, ds2],
        n_components=3,
        model_type="Sequential",
        taus=[1.8, 12.0, np.inf],
        irf_fwhm=0.25,
        coherent_artifact=[True, False],
        spectra_mode="shared",
        ground_state=_gs(probe),
        gs_scale=alpha,
        fixed_spectra={
            "B": pr.ReferenceSpectrumSpec((x_raw, _ref_b(x_raw)), kind="absorption", fit_shift="shared"),
            "C": pr.ReferenceSpectrumSpec((x_raw, _ref_c(x_raw)), kind="absorption", fit_shift="shared"),
        },
    )
    assert jfit.converged
    assert jfit.taus[0] == pytest.approx(2.5, rel=1e-2)
    assert jfit.taus[1] == pytest.approx(8.0, rel=1e-2)
    assert jfit.etas[1] == pytest.approx(0.7, rel=1e-2)
    assert jfit.fixed_spectra_info[1]["shift_coeffs"][0] == pytest.approx(shift_true, abs=0.05)
    assert jfit.fixed_spectra_info[2]["shift_coeffs"][0] == pytest.approx(shift_true, abs=0.05)


# --------------------------------------------------------------------------- #
#       4. Single-Dataset Branched Target Identifiability & Plain Arrays      #
# --------------------------------------------------------------------------- #
def test_branched_target_identifiability_recovered_by_pinned_spectrum():
    scheme = pr.scheme_from_text(
        """
        A -> B : k1
        A -> C : k2
        B -> : k3
        C -> : k4
        c0: A=1
        """.strip()
    )
    # True rates: k1=1/5=0.2, k2=1/10=0.1, k3=1/20=0.05, k4=1/40=0.025
    taus_true = [5.0, 10.0, 20.0, 40.0]
    t = np.linspace(0.0, 80.0, 70)
    probe = np.linspace(420.0, 680.0, 50)
    mod = pr.TargetModel(n_components=3, scheme=scheme)
    C = mod.concentrations(t, taus=taus_true)
    s_a = _gaussian(probe, 470.0, 20.0, amp=1.0)
    s_b = _gaussian(probe, 550.0, 22.0, amp=1.3)
    s_c = _gaussian(probe, 620.0, 20.0, amp=0.9)
    D = C @ np.column_stack([s_a, s_b, s_c]).T

    fit = pr.fit_target(
        D,
        t,
        probe=probe,
        scheme=scheme,
        taus=[3.5, 14.0, 15.0, 50.0],
        fixed_spectra={"B": pr.ReferenceSpectrumSpec(s_b, scale=1.0)},
    )
    assert fit.converged
    np.testing.assert_allclose(fit.taus, taus_true, rtol=1e-2)
    np.testing.assert_allclose(fit.S[:, 1], s_b, atol=1e-8)
    np.testing.assert_allclose(fit.S[:, 2], s_c, atol=1e-3)


def test_plain_array_fixed_spectra_without_probe():
    t = np.linspace(0.0, 30.0, 40)
    p = np.linspace(0.0, 1.0, 25)
    s0 = np.sin(np.pi * p)
    s1 = np.cos(0.5 * np.pi * p)
    C = np.column_stack([np.exp(-t / 4.0), 1.0 - np.exp(-t / 4.0)])
    D = C @ np.column_stack([s0, 1.5 * s1]).T
    fit = pr.fit_global(
        D,
        t,
        n_components=2,
        model_type="Sequential",
        taus=[2.5, np.inf],
        fixed_spectra={1: s1},
    )
    assert fit.taus[0] == pytest.approx(4.0, rel=1e-3)
    assert fit.fixed_spectra_info[1]["scale"] == pytest.approx(1.5, rel=1e-3)


# --------------------------------------------------------------------------- #
#       5. Joint Independent Mode, Sessions, Reports, CSV & Script Export     #
# --------------------------------------------------------------------------- #
def test_joint_independent_diff_axes_and_roundtrip_export_script(tmp_path: Path):
    t = np.linspace(0.0, 30.0, 45)
    p_vis = np.linspace(450.0, 680.0, 40)
    p_ir = np.linspace(1920.0, 2060.0, 30)

    s_vis_a = _gaussian(p_vis, 500.0, 22.0)
    s_vis_b = _gaussian(p_vis, 600.0, 25.0)
    s_ir_a = _gaussian(p_ir, 1960.0, 10.0)
    s_ir_b = _gaussian(p_ir, 2020.0, 11.0)

    C = np.column_stack([np.exp(-t / 5.0), 1.0 - np.exp(-t / 5.0)])
    D_vis = C @ np.column_stack([s_vis_a, 1.2 * s_vis_b]).T
    D_ir = C @ np.column_stack([s_ir_a, s_ir_b]).T

    ds_vis = pm.Dataset1D(D_vis[:, :, None], t, p_vis, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    ds_ir = pm.Dataset1D(D_ir[:, :, None], t, p_ir, {"unitsT_ltx": "ps", "unitsL_ltx": "cm^{-1}"})

    # Write reference file for ds_vis species B
    ref_path = tmp_path / "vis_B_ref.csv"
    np.savetxt(ref_path, np.column_stack([p_vis, s_vis_b]), delimiter=",")

    jfit = pr.fit_global_joint(
        [
            pr.JointDatasetSpec(
                ds_vis,
                label="Vis",
                fixed_spectra={"B": pr.ReferenceSpectrumSpec(ref_path, scale="free")},
                zero_windows={"A": (620.0, 680.0)},
            ),
            pr.JointDatasetSpec(ds_ir, label="MidIR"),
        ],
        n_components=2,
        model_type="Sequential",
        taus=[3.0, np.inf],
        spectra_mode="independent",
    )
    assert jfit.taus[0] == pytest.approx(5.0, rel=1e-3)
    assert jfit[0].fixed_spectra_info[1]["scale"] == pytest.approx(1.2, rel=1e-3)
    assert 0 in jfit[0].zero_windows
    assert np.all(jfit[0].S[(p_vis >= 620.0) & (p_vis <= 680.0), 0] == 0.0)
    assert jfit[1].fixed_spectra_info is None

    # Save & reload .prfit
    prfit_path = tmp_path / "joint_constrained.prfit"
    pr.save_fit(prfit_path, jfit)
    loaded = pr.load_fit(prfit_path)
    assert isinstance(loaded, pr.LoadedJointFit)
    assert loaded[0].fixed_spectra_info[1]["scale"] == pytest.approx(1.2, rel=1e-3)
    assert "shape-only" in loaded.summary()

    # Check report & CSV export headers
    rep = loaded.format_report()
    assert "Spectral Constraints [Vis]" in rep
    assert "Zero window A" in rep

    csv_path = loaded.export_spectra(tmp_path / "joint_specs.csv")
    hdr_line = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "shape-only scale=1.2" in hdr_line

    # Check extract_species_spectrum helper
    px, py = pr.extract_species_spectrum(loaded, "B", dataset_index=0)
    np.testing.assert_allclose(py, 1.2 * s_vis_b, atol=1e-3)
    assert px.size == p_vis.size


def test_single_fit_script_export_executes_reproducibly(tmp_path: Path):
    t = np.linspace(0.0, 30.0, 40)
    probe = np.linspace(450.0, 650.0, 45)
    x_raw = np.linspace(410.0, 690.0, 200)
    y_raw = _gaussian(x_raw, 590.0, 18.0)

    s_a = _gaussian(probe, 500.0, 20.0)
    s_b = 1.35 * _gaussian(probe - 1.7, 590.0, 18.0)
    C = np.column_stack([np.exp(-t / 4.2), 1.0 - np.exp(-t / 4.2)])
    D = C @ np.column_stack([s_a, s_b]).T
    pdat_path = tmp_path / "scan.pdat"
    pm.write_pdat(pdat_path, t, probe, D, time_unit="ps", probe_unit="nm")
    ds_loaded = pm.load_1D(str(pdat_path), data_type="PDAT")

    ref_file = tmp_path / "ref_b.txt"
    np.savetxt(ref_file, np.column_stack([x_raw, y_raw]), delimiter="\t")

    fit = pr.fit_global(
        ds_loaded,
        n_components=2,
        model_type="Sequential",
        taus=[2.5, np.inf],
        fixed_spectra={
            "B": pr.ReferenceSpectrumSpec(
                ref_file, scale="free", fit_shift=True, warp_mode="constant"
            )
        },
        zero_windows={"A": (610.0, 650.0)},
    )

    prfit_path = pr.save_fit(tmp_path / "single.prfit", fit)
    loaded = pr.load_fit(prfit_path)

    # Test script generated from live fit (file-backed) AND from LoadedFit (with file or inline)
    script = loaded.to_python_script(include_plots=False)
    ns: dict = {}
    exec(compile(script, "repro_script.py", "exec"), ns)
    repro = ns["result"]
    assert repro.taus[0] == pytest.approx(fit.taus[0], rel=1e-4)
    np.testing.assert_allclose(repro.S, fit.S, atol=1e-4)

    # Inline-array script (remove source_path on metadata)
    loaded_mem = pr.load_fit(prfit_path)
    loaded_mem.meta["fixed_spectra_info"][1]["source_path"] = None
    script_inline = loaded_mem.to_python_script(include_plots=False)
    assert "np.array(" in script_inline
    ns2: dict = {}
    exec(compile(script_inline, "repro_inline.py", "exec"), ns2)
    np.testing.assert_allclose(ns2["result"].S, fit.S, atol=1e-4)


# --------------------------------------------------------------------------- #
#                         6. Headless Qt GUI Tests                            #
# --------------------------------------------------------------------------- #
def test_gui_spectral_constraints_dialog_mainwindow_and_joint_dialog(tmp_path: Path):
    qt_core = pytest.importorskip("PyQt6.QtCore")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    os.environ.setdefault("QT_API", "pyqt6")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])

    from pyrate_ta.gui.joint_dialog import JointFitDialog
    from pyrate_ta.gui.main_window import MainWindow
    from pyrate_ta.gui.spectral_constraints_dialog import (
        COL_FIT_SHIFT,
        COL_SCALE_MODE,
        COL_SHIFT,
        COL_WARP,
        COL_ZERO_WIN,
        SpectralConstraintsDialog,
        entries_to_engine_kwargs,
    )

    t = np.linspace(0.0, 25.0, 35)
    probe = np.linspace(450.0, 650.0, 40)
    s_a = _gaussian(probe, 500.0, 20.0)
    s_b = _gaussian(probe, 590.0, 18.0)
    C = np.column_stack([np.exp(-t / 3.5), 1.0 - np.exp(-t / 3.5)])
    D = C @ np.column_stack([s_a, 1.2 * s_b]).T
    ds = pm.Dataset1D(D[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pdat_path = tmp_path / "gui_scan.pdat"
    pm.write_pdat(pdat_path, t, probe, D, time_unit="ps", probe_unit="nm")

    ref_file = tmp_path / "gui_ref_b.csv"
    np.savetxt(ref_file, np.column_stack([probe, s_b]), delimiter=",")

    dlg = SpectralConstraintsDialog(
        species_labels=["A", "B"],
        probe=probe,
        probe_unit="nm",
    )
    dlg._attach_file(1, ref_file)
    dlg.table.cellWidget(1, COL_SCALE_MODE).setCurrentIndex(0)
    dlg.table.cellWidget(1, COL_WARP).setCurrentIndex(2)  # Linear
    dlg.table.cellWidget(1, COL_SHIFT).setText("0")
    dlg.table.cellWidget(1, COL_FIT_SHIFT).findChild(qt_widgets.QCheckBox).setChecked(True)
    dlg.table.cellWidget(0, COL_ZERO_WIN).setText("610-650")
    dlg._on_accept()
    assert dlg.result() == qt_widgets.QDialog.DialogCode.Accepted
    kw = entries_to_engine_kwargs(dlg.result_entries(), ["A", "B"])
    assert 1 in kw["fixed_spectra"]
    assert kw["fixed_spectra"][1].warp_mode == "linear"
    assert 0 in kw["zero_windows"]
    dlg.close()

    # MainWindow wiring + run_fit
    win = MainWindow()
    win.load_path(str(pdat_path))
    win._set_component_count(2)
    win.GaussianIRFCheckBox.setChecked(False)
    win.IRFtable.item(0, 0).setText("0")
    win.IRFtable.item(0, 3).setCheckState(qt_core.Qt.CheckState.Checked)
    win._spectral_constraints = dlg.result_entries()
    win._sync_spectral_constraints()
    assert "Spectral Constraints (2)" in win.SpectralConstraintsButton.text()
    win.RateFitTable.item(0, 0).setText("2.0")
    win.RateFitTable.item(1, 0).setText("inf")
    win.run_fit(preview=False)
    assert win.fit_result is not None
    assert win.fit_result.taus[0] == pytest.approx(3.5, rel=1e-2)
    assert win.fit_result.fixed_spectra_info[1]["scale"] == pytest.approx(1.2, rel=1e-2)
    win.close()

    # JointFitDialog wiring (shared mode)
    jdlg = JointFitDialog(initial_dataset=ds, initial_path=str(pdat_path))
    jdlg.add_dataset(ds, path=str(pdat_path), label="scan2")
    idx_sh = jdlg.spectra_mode_combo.findData("shared")
    jdlg.spectra_mode_combo.setCurrentIndex(idx_sh)
    jdlg._shared_constraints = dlg.result_entries()
    jdlg._sync_constraints_ui()
    assert "Spectral Constraints (2)" in jdlg.SpectralConstraintsBtn.text()
    jres = jdlg.run_joint_fit(preview=True)
    assert jres is not None
    assert jres.fixed_spectra_info is not None
    assert 1 in jres.fixed_spectra_info
    jdlg.close()
    app.processEvents()
