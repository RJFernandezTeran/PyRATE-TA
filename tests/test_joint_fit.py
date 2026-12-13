"""Tests for joint multi-dataset global and target fitting (Mode A & Mode B)."""

from __future__ import annotations

import ast
import logging
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pymorgan as pm
import pytest

import pyrate_ta as pr


def _gaussian_band(probe: np.ndarray, center: float, width: float, amp: float = 1.0) -> np.ndarray:
    return amp * np.exp(-0.5 * ((probe - center) / width) ** 2)


def test_single_dataset_parity_mode_a_and_mode_b():
    """fit_global_joint([ds]) and fit_target_joint([ds]) match single-dataset fits closely."""
    t = np.concatenate([np.linspace(-0.5, 0.5, 10), np.geomspace(0.6, 400.0, 40)])
    probe = np.linspace(450.0, 650.0, 28)
    m_seq = pr.make_model("Sequential", 2, t0=0.05, irf_fwhm=0.22)
    C = m_seq.concentrations(t, taus=[4.0, 85.0])
    S = np.column_stack([
        _gaussian_band(probe, 500.0, 18.0, 1.0),
        _gaussian_band(probe, 570.0, 22.0, 0.7),
    ])
    rng = np.random.default_rng(1)
    sigma = np.full((t.size, probe.size, 1), 0.01)
    D = C @ S.T + rng.normal(0.0, 0.01, size=(t.size, probe.size))
    ds = pm.Dataset1D(
        D[:, :, None],
        t,
        probe,
        {"unitsT_ltx": "ps", "unitsL_ltx": "nm"},
        Zstdv=sigma,
    )

    ref_g = pr.fit_global(
        ds, taus=[2.5, 60.0], irf_fwhm=0.22, t0=0.05, model_type="Sequential", use_weights=True
    )
    for mode in ("independent", "shared"):
        jg = pr.fit_global_joint(
            [ds],
            taus=[2.5, 60.0],
            irf_fwhm=0.22,
            t0=0.05,
            model_type="Sequential",
            spectra_mode=mode,
            use_weights=True,
        )
        assert np.allclose(jg.taus, ref_g.taus, rtol=1e-7)
        assert np.allclose(jg.tau_err, ref_g.tau_err, rtol=1e-5)
        assert np.allclose(jg[0].S, ref_g.S, rtol=1e-6)
        assert np.allclose(jg[0].C, ref_g.C, rtol=1e-6)
        assert np.allclose(jg[0].R, ref_g.R, atol=1e-8)
        assert np.isclose(jg.statistic.value, ref_g.statistic.value, rtol=1e-6)
        assert jg.statistic.dof == ref_g.statistic.dof

    scheme = pr.scheme_from_text("A -> B : k1\nB -> : k2")
    ref_t = pr.fit_target(
        ds, scheme=scheme, taus=[2.5, 60.0], irf_fwhm=0.22, t0=0.05, use_weights=True
    )
    jt = pr.fit_target_joint(
        [ds], scheme=scheme, taus=[2.5, 60.0], irf_fwhm=0.22, t0=0.05, spectra_mode="shared", use_weights=True
    )
    assert np.allclose(jt.taus, ref_t.taus, rtol=1e-7)
    assert np.allclose(jt.tau_err, ref_t.tau_err, rtol=1e-5)
    assert np.isclose(jt.statistic.value, ref_t.statistic.value, rtol=1e-6)


def test_uvvis_plus_pfid_clipped_trir_workflow(caplog):
    """Joint UV-Vis + pFID-clipped TRIR recovers all lifetimes, handles dead early state & auto-guards."""
    rng = np.random.default_rng(42)

    # 1. UV-Vis TA: fine grid around t0 = 0.04 ps, 64 pixels, ~30 mOD, sigma = 0.25 mOD + XPM
    t_vis = np.concatenate(
        [np.linspace(-1.0, -0.15, 10), np.linspace(-0.12, 0.35, 22), np.geomspace(0.4, 600.0, 38)]
    )
    p_vis = np.linspace(420.0, 680.0, 64)
    m_vis = pr.make_model("Sequential", 3, t0=0.04, irf_fwhm=0.09, coherent_artifact=True)
    C_vis_full = m_vis.concentrations(t_vis, taus=[0.055, 8.0, 220.0])
    # Component 3 (tau3 = 220 ps) is nearly silent in UV-Vis
    S_vis = np.column_stack([
        _gaussian_band(p_vis, 490.0, 25.0, 32.0),
        _gaussian_band(p_vis, 560.0, 30.0, 26.0),
        _gaussian_band(p_vis, 620.0, 20.0, 0.2),
        _gaussian_band(p_vis, 520.0, 40.0, 8.0),
        _gaussian_band(p_vis, 510.0, 35.0, -4.0),
        _gaussian_band(p_vis, 540.0, 30.0, 3.0),
    ])
    D_vis = C_vis_full @ S_vis.T + rng.normal(0.0, 0.25, size=(t_vis.size, p_vis.size))
    ds_vis = pm.Dataset1D(
        D_vis[:, :, None], t_vis, p_vis, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"}
    )

    # 2. TRIR: 16 pixels, ~0.3 mOD (100x weaker than UV-Vis), sigma = 0.003 mOD, strong pFID for t < 0.18 ps
    t_ir = np.concatenate([np.linspace(-1.5, 0.18, 18), np.geomspace(0.20, 800.0, 42)])
    p_ir = np.linspace(1920.0, 2060.0, 16)
    m_ir = pr.make_model("Sequential", 3, t0=0.0, irf_fwhm=0.14)
    C_ir = m_ir.concentrations(t_ir, taus=[0.055, 8.0, 220.0])
    S_ir = np.column_stack([
        _gaussian_band(p_ir, 1955.0, 10.0, 0.25),
        _gaussian_band(p_ir, 1985.0, 10.0, 0.28),
        _gaussian_band(p_ir, 2025.0, 11.0, 0.32),
    ])
    D_ir = C_ir @ S_ir.T + rng.normal(0.0, 0.003, size=(t_ir.size, p_ir.size))
    # Inject strong oscillatory perturbed FID in [-1.5, 0.18] ps on IR bleach channels
    pfid_mask = t_ir < 0.18
    pfid_band = _gaussian_band(p_ir, 1990.0, 15.0, 2.5)
    D_ir[pfid_mask, :] += np.cos(15.0 * t_ir[pfid_mask])[:, None] * pfid_band[None, :]
    ds_ir = pm.Dataset1D(
        D_ir[:, :, None], t_ir, p_ir, {"unitsT_ltx": "ps", "unitsL_ltx": "cm^{-1}"}
    )

    # Test auto-guard when user passes scalar fit_t0=True & coherent_artifact=True with t_min=[None, 0.2]
    with caplog.at_level(logging.WARNING):
        fit = pr.fit_global_joint(
            [ds_vis, ds_ir],
            n_components=3,
            model_type="Sequential",
            spectra_mode="independent",
            taus=[0.07, 6.0, 180.0],
            delay_range=[(-2.0, None), (-2.0, None)],
            t_min=[None, 0.2],
            fit_t0=True,
            t0=[0.01, 0.0],
            irf_fwhm=[0.09, 0.14],
            coherent_artifact=True,
            use_weights=False,
            balance="auto",
            equalize_dataset_weights=True,
            labels=["UVVis", "TRIR"],
        )

    assert fit.converged
    assert fit[1].n_artifact == 0
    assert "t0_2" not in fit.param_names
    assert any("no rising edge" in rec.message for rec in caplog.records)

    assert np.isclose(fit.taus[0], 0.055, rtol=0.20)
    assert np.isclose(fit.taus[1], 8.0, rtol=0.10)
    assert np.isclose(fit.taus[2], 220.0, rtol=0.10)
    assert np.isclose(fit.t0s[0], 0.04, atol=0.015)
    assert np.all(np.isfinite(fit.tau_err))

    # Also test extreme 30 fs ultrafast component -> unobservable in TRIR (t >= 0.2 ps) -> zeroed cleanly
    m_vis_fast = pr.make_model("Sequential", 3, t0=0.0, irf_fwhm=0.08)
    m_ir_fast = pr.make_model("Sequential", 3, t0=0.0, irf_fwhm=0.14)
    D_vis_f = m_vis_fast.concentrations(t_vis, taus=[0.03, 8.0, 220.0]) @ S_vis[:, :3].T
    D_ir_f = m_ir_fast.concentrations(t_ir, taus=[0.03, 8.0, 220.0]) @ S_ir.T
    ds_vf = pm.Dataset1D(D_vis_f[:, :, None], t_vis, p_vis, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    ds_if = pm.Dataset1D(D_ir_f[:, :, None], t_ir, p_ir, {"unitsT_ltx": "ps", "unitsL_ltx": "cm^{-1}"})
    gs_ir_ref = _gaussian_band(p_ir, 1995.0, 12.0, 1.0)
    fit_dead = pr.fit_global_joint(
        [ds_vf, ds_if],
        n_components=3,
        model_type="Sequential",
        taus=[0.03, 8.0, 220.0],
        fixed=[True, False, False],
        delay_range=[(-2.0, None), (-2.0, None)],
        t_min=[None, 0.2],
        irf_fwhm=[0.08, 0.14],
        ground_state=[None, gs_ir_ref],
        dead_population_tol=1e-2,
    )
    assert np.allclose(fit_dead[1].S[:, 0], 0.0)
    assert fit_dead[1].settings["observable_species"][0] is False
    # Zeroed dead species must NOT invent a fake +alpha * GS copy in S_abs[:, 0]
    assert np.allclose(fit_dead[1].S_abs[:, 0], 0.0)


def test_pixel_count_block_equalization_and_sandwich_uncertainties():
    """Equalizing a 256-pixel dataset vs 16-pixel dataset avoids systematic bias & respects sandwich covariance."""
    rng = np.random.default_rng(9)
    t = np.concatenate([np.linspace(-0.5, 0.4, 8), np.geomspace(0.5, 300.0, 35)])

    # 256-pixel dataset carrying tau1 = 5 ps + small tau2 = 80 ps perturbation from true dynamics
    p_big = np.linspace(400.0, 700.0, 256)
    p_small = np.linspace(1900.0, 2050.0, 16)
    m = pr.make_model("Sequential", 2, irf_fwhm=0.2)
    C_true = m.concentrations(t, taus=[5.0, 80.0])
    # Deliberate slight systematic model mismatch in big dataset pulling tau2 toward 110 ps if weighted 16:1
    C_sys = m.concentrations(t, taus=[5.0, 110.0])
    D_big = (
        0.5 * C_true @ np.outer(np.ones(1), _gaussian_band(p_big, 500.0, 40.0, 10.0)).repeat(2, axis=0)
        + 0.5 * C_sys @ np.column_stack([_gaussian_band(p_big, 500.0, 40.0, 0.0), _gaussian_band(p_big, 600.0, 40.0, 2.0)]).T
        + rng.normal(0.0, 0.05, size=(t.size, p_big.size))
    )
    D_small = (
        C_true @ np.column_stack([
            _gaussian_band(p_small, 1940.0, 15.0, 1.0),
            _gaussian_band(p_small, 2000.0, 15.0, 10.0),
        ]).T
        + rng.normal(0.0, 0.05, size=(t.size, p_small.size))
    )
    ds_big = pm.Dataset1D(
        D_big[:, :, None],
        t,
        p_big,
        {"unitsT_ltx": "ps", "unitsL_ltx": "nm"},
        Zstdv=np.full((*D_big.shape, 1), 0.05),
    )
    ds_small = pm.Dataset1D(
        D_small[:, :, None],
        t,
        p_small,
        {"unitsT_ltx": "ps", "unitsL_ltx": "cm^{-1}"},
        Zstdv=np.full((*D_small.shape, 1), 0.05),
    )

    fit_eq = pr.fit_global_joint(
        [ds_big, ds_small],
        taus=[4.0, 65.0],
        irf_fwhm=0.2,
        model_type="Sequential",
        use_weights=True,
        equalize_dataset_weights=True,
    )
    fit_raw = pr.fit_global_joint(
        [ds_big, ds_small],
        taus=[4.0, 65.0],
        irf_fwhm=0.2,
        model_type="Sequential",
        use_weights=True,
        equalize_dataset_weights=False,
    )

    assert fit_eq.statistic.kind == "chi2_red"
    assert fit_eq.alpha_equalize[1] > fit_eq.alpha_equalize[0]
    assert np.isclose(fit_eq.alpha_equalize[1] / fit_eq.alpha_equalize[0], 4.0, rtol=1e-6)
    # Equalized fit stays much closer to the 16-pixel TRIR truth (tau2 = 80 ps) than raw 16:1 point count
    assert abs(fit_eq.taus[1] - 80.0) < abs(fit_raw.taus[1] - 80.0)
    assert np.all(np.isfinite(fit_eq.tau_err))


def test_time_unit_alignment_fs_plus_ns():
    """SI time units ('fs' + 'ns') align to Dataset 0 ('fs') and recover lifetimes across 5 decades."""
    t_fs = np.concatenate([np.linspace(-200.0, 500.0, 15), np.geomspace(600.0, 5e4, 25)])
    t_ns = np.geomspace(0.01, 40.0, 35)  # 10 ps to 40 ns
    p1 = np.linspace(450.0, 600.0, 16)
    p2 = np.linspace(500.0, 700.0, 16)

    tau1_fs = 280.0
    tau2_fs = 1.2e7  # 12 ns
    m1 = pr.make_model("Parallel", 2, irf_fwhm=110.0)
    m2 = pr.make_model("Parallel", 2, irf_fwhm=0.0001)
    C1 = m1.concentrations(t_fs, taus=[tau1_fs, tau2_fs])
    C2 = m2.concentrations(t_ns * 1e6, taus=[tau1_fs, tau2_fs])
    S1 = np.column_stack([_gaussian_band(p1, 500.0, 20.0, 1.0), _gaussian_band(p1, 550.0, 20.0, 0.2)])
    S2 = np.column_stack([_gaussian_band(p2, 560.0, 20.0, 0.1), _gaussian_band(p2, 620.0, 25.0, 1.0)])

    ds_fs = pm.Dataset1D((C1 @ S1.T)[:, :, None], t_fs, p1, {"unitsT_ltx": "fs", "unitsL_ltx": "nm"})
    ds_ns = pm.Dataset1D((C2 @ S2.T)[:, :, None], t_ns, p2, {"unitsT_ltx": "ns", "unitsL_ltx": "nm"})

    fit = pr.fit_global_joint(
        [ds_fs, ds_ns],
        taus=[200.0, 8e6],
        irf_fwhm=[110.0, 0.0001],
        delay_range=[(-200.0, 5e4), (0.01, 40.0)],
        model_type="Parallel",
    )
    assert fit.settings["time_unit"] == "fs"
    assert np.isclose(fit.taus[0], tau1_fs, rtol=1e-2)
    assert np.isclose(fit.taus[1], tau2_fs, rtol=1e-2)

    with pytest.raises(ValueError, match="align_time_units=True"):
        pr.fit_global_joint(
            [ds_fs, ds_ns],
            taus=[200.0, 8e6],
            irf_fwhm=[110.0, 0.0001],
            delay_range=[(-200.0, 5e4), (0.01, 40.0)],
            align_time_units=False,
        )


def test_multidetector_dataset1d_expansion():
    """Single Dataset1D with 2 detector channels expands into a 2-channel joint fit cleanly."""
    t = np.concatenate([np.linspace(-0.5, 0.5, 8), np.geomspace(0.6, 200.0, 30)])
    probe = np.linspace(460.0, 620.0, 24)
    m = pr.make_model("Sequential", 2, t0=0.07, irf_fwhm=0.22)
    C = m.concentrations(t, taus=[5.0, 60.0])
    S_par = np.column_stack([_gaussian_band(probe, 500.0, 20.0, 1.0), _gaussian_band(probe, 560.0, 20.0, 0.8)])
    S_perp = np.column_stack([_gaussian_band(probe, 500.0, 20.0, 0.4), _gaussian_band(probe, 560.0, 20.0, 0.6)])
    Z = np.stack([C @ S_par.T, C @ S_perp.T], axis=2)
    ds = pm.Dataset1D(Z, t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})

    fit = pr.fit_global_joint(
        ds,
        taus=[3.0, 40.0],
        irf_fwhm=0.22,
        fit_t0="shared",
        t0=0.0,
        model_type="Sequential",
    )
    assert len(fit) == 2
    assert fit.t0_mode == "shared"
    assert np.isclose(fit.t0s[0], 0.07, atol=1e-4)
    assert np.isclose(fit.t0s[1], 0.07, atol=1e-4)
    assert np.allclose(fit.taus, [5.0, 60.0], rtol=1e-3)


def test_mode_b_branched_target_identifiability_and_gsb(tmp_path):
    """Mode B with varied initial c0 uniquely identifies branched Target yields + free eta + GSB."""
    rng = np.random.default_rng(123)
    t = np.concatenate([np.linspace(-0.5, 0.4, 8), np.geomspace(0.5, 400.0, 42)])
    probe = np.linspace(450.0, 650.0, 36)
    scheme = pr.scheme_from_text("A -> B : k1\nA -> C : k2\nB -> : k3\nC -> : k4")
    true_taus = np.array([10.0, 30.0, 70.0, 110.0])  # Phi_B = 0.75, Phi_C = 0.25

    gs = _gaussian_band(probe, 515.0, 16.0, 1.0)
    S_abs_true = np.column_stack([
        _gaussian_band(probe, 475.0, 18.0, 1.1),
        _gaussian_band(probe, 550.0, 18.0, 0.9),
        _gaussian_band(probe, 610.0, 18.0, 0.8),
    ])
    alpha_gsb = 0.45
    S_diff_true = S_abs_true - alpha_gsb * gs[:, None]

    from pyrate_ta.models.propagator import concentrations

    m = pr.make_model("Target", scheme=scheme, irf_fwhm=0.22)
    K_true = m.rate_matrix(true_taus)
    c0_1 = np.array([1.0, 0.0, 0.0])
    c0_2 = np.array([0.4, 0.6, 0.0])
    eta2_true = 0.65

    C1 = concentrations(K_true, c0_1, t, irf_fwhm=0.22)
    C2 = concentrations(K_true, c0_2, t, irf_fwhm=0.22)
    D1 = C1 @ S_diff_true.T + rng.normal(0.0, 0.005, size=(t.size, probe.size))
    D2 = eta2_true * (C2 @ S_diff_true.T) + rng.normal(0.0, 0.005, size=(t.size, probe.size))

    ds1 = pm.Dataset1D(D1[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    ds2 = pm.Dataset1D(D2[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})
    pm.export_pdat(ds1, tmp_path / "pump_A.pdat")
    pm.export_pdat(ds2, tmp_path / "pump_AB.pdat")
    ds1 = pm.load_1D(str(tmp_path / "pump_A.pdat"), data_type="PDAT")
    ds2 = pm.load_1D(str(tmp_path / "pump_AB.pdat"), data_type="PDAT")

    fit = pr.fit_target_joint(
        [ds1, ds2],
        scheme=scheme,
        taus=[14.0, 22.0, 60.0, 125.0],
        spectra_mode="shared",
        c0=[c0_1, c0_2],
        irf_fwhm=0.22,
        ground_state=gs,
        gs_scale=alpha_gsb,
        constrain_esa_positive=True,
        labels=["pump_A", "pump_AB"],
    )
    assert fit.converged
    assert fit.identifiable is True
    assert np.allclose(fit.taus, true_taus, rtol=0.05)
    assert np.isclose(fit.etas[0], 1.0)
    assert np.isclose(fit.etas[1], eta2_true, rtol=0.05)
    assert np.isfinite(fit.eta_err[1])
    assert fit.S_abs is not None
    assert float(np.min(fit.S_abs)) >= -1e-6

    # Gauge guard: freeing all eta_d must raise
    with pytest.raises(ValueError, match="at least one dataset scale factor eta"):
        pr.fit_target_joint(
            [ds1, ds2],
            scheme=scheme,
            taus=true_taus,
            spectra_mode="shared",
            c0=[c0_1, c0_2],
            eta_fixed=[False, False],
            irf_fwhm=0.22,
        )

    # Probe mismatch checks
    probe_shift = probe + 3.0
    ds_shift = pm.Dataset1D(
        eta2_true * (C2 @ np.column_stack([
            np.interp(probe_shift, probe, S_diff_true[:, 0]),
            np.interp(probe_shift, probe, S_diff_true[:, 1]),
            np.interp(probe_shift, probe, S_diff_true[:, 2]),
        ]).T)[:, :, None],
        t,
        probe_shift,
        dict(getattr(ds1, "units", None) or {"unitsT_ltx": "ps", "unitsL_ltx": "nm"}),
    )
    with pytest.raises(ValueError, match="spectra_mode='independent'"):
        pr.fit_target_joint(
            [ds1, ds_shift],
            scheme=scheme,
            taus=true_taus,
            spectra_mode="shared",
            c0=[c0_1, c0_2],
            irf_fwhm=0.22,
            align_probes="strict",
        )
    fit_interp = pr.fit_target_joint(
        [ds1, ds_shift],
        scheme=scheme,
        taus=true_taus,
        spectra_mode="shared",
        c0=[c0_1, c0_2],
        irf_fwhm=0.22,
        align_probes="interpolate",
    )
    assert fit_interp.converged
    assert np.allclose(fit_interp.taus, true_taus, rtol=0.05)


def test_zero_populated_compartment_mode_a_weighted():
    """Weighted Mode A fit with unpopulated zero columns in C does not zero out populated spectra."""
    t = np.linspace(0.5, 50.0, 25)
    p = np.linspace(450.0, 600.0, 20)
    scheme = pr.scheme_from_text("A -> : k1\nB -> : k2")
    m = pr.make_model("Target", scheme=scheme, irf_fwhm=0.2)
    K = m.rate_matrix([4.0, 20.0])
    from pyrate_ta.models.propagator import concentrations

    C1 = concentrations(K, [1.0, 0.0], t, irf_fwhm=0.2)
    C2 = concentrations(K, [0.0, 1.0], t, irf_fwhm=0.2)
    S1 = _gaussian_band(p, 500.0, 15.0, 1.0)[:, None]
    S2 = _gaussian_band(p, 550.0, 15.0, 1.2)[:, None]

    # Heteroscedastic weights (force per-pixel _solve_per_pixel path in varpro)
    rng = np.random.default_rng(5)
    sig1 = 0.01 + 0.005 * rng.random((t.size, p.size))
    sig2 = 0.01 + 0.005 * rng.random((t.size, p.size))
    D1 = C1[:, :1] @ S1.T
    D2 = C2[:, 1:2] @ S2.T
    ds1 = pm.Dataset1D(D1[:, :, None], t, p, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"}, Zstdv=sig1[:, :, None])
    ds2 = pm.Dataset1D(D2[:, :, None], t, p, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"}, Zstdv=sig2[:, :, None])

    fit = pr.fit_target_joint(
        [ds1, ds2],
        scheme=scheme,
        taus=[3.0, 15.0],
        spectra_mode="independent",
        c0=[[1.0, 0.0], [0.0, 1.0]],
        irf_fwhm=0.2,
        use_weights=True,
    )
    assert np.allclose(fit.taus, [4.0, 20.0], rtol=1e-3)
    assert np.allclose(fit[0].S[:, 0], S1[:, 0], rtol=1e-3)
    assert np.allclose(fit[0].S[:, 1], 0.0)
    assert np.allclose(fit[1].S[:, 1], S2[:, 0], rtol=1e-3)
    assert np.allclose(fit[1].S[:, 0], 0.0)


def test_joint_session_v2_export_and_python_script_roundtrip(tmp_path):
    """Session v2 (.prfit), folder/ZIP export, preview_global_joint, and to_python_script execute."""
    t = np.concatenate([np.linspace(-0.5, 0.4, 8), np.geomspace(0.5, 300.0, 32)])
    probe = np.linspace(450.0, 650.0, 24)
    scheme = pr.scheme_from_text("A -> B : k1\nA -> C : k2\nB -> : k3\nC -> : k4")
    m = pr.make_model("Target", scheme=scheme, irf_fwhm=0.22)
    K = m.rate_matrix([10.0, 30.0, 60.0, 100.0])
    from pyrate_ta.models.propagator import concentrations

    S_true = np.column_stack([
        _gaussian_band(probe, 480.0, 16.0, 1.0),
        _gaussian_band(probe, 540.0, 18.0, 0.8),
        _gaussian_band(probe, 600.0, 20.0, 0.6),
    ])
    D1 = concentrations(K, [1.0, 0.0, 0.0], t, irf_fwhm=0.22) @ S_true.T
    D2 = 0.7 * (concentrations(K, [0.4, 0.6, 0.0], t, irf_fwhm=0.22) @ S_true.T)

    p1 = tmp_path / "ds_A.pdat"
    p2 = tmp_path / "ds_AB.pdat"
    pm.export_pdat(pm.Dataset1D(D1[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"}), p1)
    pm.export_pdat(pm.Dataset1D(D2[:, :, None], t, probe, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"}), p2)
    ds1 = pm.load_1D(str(p1), data_type="PDAT")
    ds2 = pm.load_1D(str(p2), data_type="PDAT")

    fit = pr.fit_target_joint(
        [ds1, ds2],
        scheme=scheme,
        taus=[12.0, 25.0, 50.0, 90.0],
        spectra_mode="shared",
        c0=[[1.0, 0.0, 0.0], [0.4, 0.6, 0.0]],
        irf_fwhm=0.22,
        labels=["pure_A", "mix_AB"],
    )

    # 1. Save & reload .prfit v2
    prfit = fit.save(tmp_path / "joint.prfit")
    loaded = pr.load_fit(prfit)
    assert isinstance(loaded, pr.LoadedJointFit)
    assert len(loaded) == 2
    assert np.allclose(loaded.taus, fit.taus)
    assert np.allclose(loaded.etas, fit.etas)
    assert np.allclose(loaded.S, fit.S)
    assert np.allclose(loaded[1].R, fit[1].R)
    assert "Joint Target fit" in loaded.summary()

    # 2. Tabular + ZIP export
    exp_dir = tmp_path / "exports"
    paths = fit.export_results(exp_dir, datasets=[ds1, ds2])
    assert isinstance(paths, pr.ExportedJointFitPaths)
    assert paths.summary.exists()
    assert paths.shared_spectra is not None and paths.shared_spectra.exists()
    assert len(paths.datasets) == 2
    assert all(p.spectra.exists() and p.concentrations.exists() for p in paths.datasets)

    zip_paths = loaded.export_results(tmp_path / "joint_bundle.zip", as_zip=True)
    assert zip_paths.archive is not None and zip_paths.archive.exists()

    # 3. Preview joint
    prev = pr.preview_global_joint(
        [ds1, ds2], taus=[10.0, 30.0, 60.0, 100.0], scheme=scheme, spectra_mode="shared", c0=[[1, 0, 0], [0.4, 0.6, 0]], etas=[1.0, 0.7], irf_fwhm=0.22
    )
    assert prev.settings.get("preview") is True
    assert prev.report is None

    # 4. Python script export (live & loaded) executes cleanly
    script_live = fit.to_python_script([ds1, ds2], include_plots=False, include_exports=False)
    script_loaded = loaded.to_python_script(include_plots=True, include_exports=True, export_dir=tmp_path / "re_exp")
    for sc in (script_live, script_loaded):
        ast.parse(sc)
        ns: dict = {}
        try:
            with patch("matplotlib.pyplot.show"):
                exec(compile(sc, "<joint_script>", "exec"), ns)
        finally:
            plt.close("all")
        assert np.allclose(ns["result"].taus, fit.taus, rtol=1e-2)
        assert np.allclose(ns["result"].etas, fit.etas, rtol=1e-2)


def test_three_technique_uvvis_trir_sparse_fel_trxps_and_units(tmp_path):
    """Mode A jointly fits UV-Vis (nm, ps) + TRIR (cm^-1, ps, t_min=0.2) + sparse FEL trXPS (eV, fs)."""
    rng = np.random.default_rng(77)
    taus_ps = np.array([2.5, 45.0, 650.0])

    # 1. UV-Vis: nm, ps, 65 delays across t0=0.03 + artefact
    t_vis = np.concatenate([np.linspace(-1.0, 0.4, 18), np.geomspace(0.45, 1200.0, 47)])
    p_vis = np.linspace(380.0, 680.0, 32)
    m_vis = pr.make_model("Sequential", 3, t0=0.03, irf_fwhm=0.11, coherent_artifact=True)
    C_vis = m_vis.concentrations(t_vis, taus=taus_ps)
    S_vis = np.column_stack([
        _gaussian_band(p_vis, 420.0, 22.0, 1.0),
        _gaussian_band(p_vis, 500.0, 28.0, 1.2),
        _gaussian_band(p_vis, 580.0, 30.0, 0.9),
    ])
    D_vis = C_vis[:, :3] @ S_vis.T + C_vis[:, 3:] @ np.ones((32, 3)).T * 0.2
    D_vis += rng.normal(0.0, 0.015, size=D_vis.shape)
    ds_vis = pm.Dataset1D(
        D_vis[:, :, None],
        t_vis,
        p_vis,
        {"unitsT_ltx": "ps", "unitsL_ltx": "nm", "unitsL_lbl": "Wavelength"},
        Zstdv=np.full((*D_vis.shape, 1), 0.015),
    )

    # 2. TRIR: cm^{-1}, ps, 50 delays, t_min=0.20 pFID clip
    t_ir = np.concatenate([np.linspace(-1.0, 0.3, 14), np.geomspace(0.35, 1200.0, 36)])
    p_ir = np.linspace(1880.0, 2100.0, 30)
    m_ir = pr.make_model("Sequential", 3, t0=0.0, irf_fwhm=0.15)
    C_ir = m_ir.concentrations(t_ir, taus=taus_ps)
    S_ir = np.column_stack([
        _gaussian_band(p_ir, 1950.0, 10.0, 2.0) - 2.2 * _gaussian_band(p_ir, 2024.0, 6.0, 1.0),
        _gaussian_band(p_ir, 1962.0, 9.0, 2.4) - 2.0 * _gaussian_band(p_ir, 2024.0, 6.0, 1.0),
        _gaussian_band(p_ir, 2005.0, 9.0, 1.7) - 1.2 * _gaussian_band(p_ir, 2024.0, 6.0, 1.0),
    ])
    D_ir = C_ir @ S_ir.T + rng.normal(0.0, 0.02, size=(t_ir.size, p_ir.size))
    D_ir[t_ir < 0.19, :] += 1.5
    ds_ir = pm.Dataset1D(
        D_ir[:, :, None],
        t_ir,
        p_ir,
        {"unitsT_ltx": "ps", "unitsL_ltx": "cm^{-1}", "unitsL_lbl": "Wavenumber"},
        Zstdv=np.full((*D_ir.shape, 1), 0.02),
    )

    # 3. Sparse FEL trXPS: eV, fs, ONLY 11 unevenly spaced delays!
    t_xps_fs = np.array(
        [150.0, 400.0, 1000.0, 2500.0, 6000.0, 15000.0, 40000.0, 1.0e5, 2.5e5, 6.0e5, 1.5e6]
    )
    p_xps = np.linspace(282.0, 294.0, 24)
    m_xps = pr.make_model("Sequential", 3, t0=0.0, irf_fwhm=120.0)
    C_xps = m_xps.concentrations(t_xps_fs, taus=taus_ps * 1e3)
    S_xps = np.column_stack([
        _gaussian_band(p_xps, 285.2, 0.6, 0.8),
        _gaussian_band(p_xps, 287.8, 0.6, 1.1),
        _gaussian_band(p_xps, 290.4, 0.7, 1.4),
    ])
    D_xps = C_xps @ S_xps.T + rng.normal(0.0, 0.012, size=(t_xps_fs.size, p_xps.size))
    ds_xps = pm.Dataset1D(
        D_xps[:, :, None],
        t_xps_fs,
        p_xps,
        {"unitsT_ltx": "fs", "unitsL_ltx": "eV", "unitsL_lbl": "Binding Energy"},
        Zstdv=np.full((*D_xps.shape, 1), 0.012),
    )

    fit = pr.fit_global_joint(
        [
            pr.JointDatasetSpec(
                data=ds_vis, label="UVVis", delay_range=(-1.0, 1200.0), t0=0.01, irf_fwhm=0.10, coherent_artifact=True
            ),
            pr.JointDatasetSpec(
                data=ds_ir, label="TRIR", delay_range=(-1.0, 1200.0), t_min=0.20, t0=0.0, irf_fwhm=0.15
            ),
            pr.JointDatasetSpec(
                data=ds_xps, label="FEL_trXPS", delay_range=(100.0, 1.6e6), t0=0.0, irf_fwhm=120.0
            ),
        ],
        taus=[2.0, 40.0, 600.0],
        model_type="Sequential",
        spectra_mode="independent",
        fit_t0=[True, False, False],
        fit_irf=[True, False, False],
        use_weights=True,
        equalize_dataset_weights=True,
    )
    assert fit.converged
    assert len(fit) == 3
    assert np.allclose(fit.taus, taus_ps, rtol=0.08)
    assert [sub.settings["probe_unit"] for sub in fit.datasets] == ["nm", "cm^{-1}", "eV"]
    assert all(sub.settings["time_unit"] == "ps" for sub in fit.datasets)

    # Probe units & aligned time units survive .prfit v2 session round-trip
    loaded = pr.load_fit(fit.save(tmp_path / "tri_technique.prfit"))
    assert [sub.settings["probe_unit"] for sub in loaded.datasets] == ["nm", "cm^{-1}", "eV"]

    # Mode B rejects incompatible probe units across techniques
    with pytest.raises(ValueError, match="matching probe units"):
        pr.fit_global_joint(
            [ds_vis, ds_ir],
            taus=[2.0, 40.0, 600.0],
            delay_range=[(-1.0, 1200.0), (0.2, 1200.0)],
            spectra_mode="shared",
            align_probes="interpolate",
        )


def test_joint_export_spectra_and_side_by_side_plotting(tmp_path):
    """Joint fits support combined/separate/ZIP export_spectra and side-by-side plot_joint_spectra."""
    import zipfile

    import matplotlib.pyplot as plt

    rng = np.random.default_rng(77)
    taus = np.array([2.5, 45.0])
    scheme = pr.scheme_from_text("A -> B : k1\nB -> : k2")
    model = pr.make_model("Target", 0, scheme=scheme, irf_fwhm=0.12)

    # Region 1: 30 probe pixels (nm), with attached GS reference
    t1 = np.concatenate([np.linspace(-0.5, 0.4, 10), np.geomspace(0.5, 250.0, 24)])
    p1 = np.linspace(380.0, 620.0, 30)
    gs1 = _gaussian_band(p1, 410.0, 18.0, 1.0)
    C1 = model.concentrations(t1, taus=taus)
    S1 = np.column_stack([
        _gaussian_band(p1, 470.0, 24.0, 2.2) - 1.4 * gs1,
        _gaussian_band(p1, 530.0, 26.0, 1.8) - 1.2 * gs1,
    ])
    D1 = C1 @ S1.T + rng.normal(0.0, 0.01, (t1.size, p1.size))
    ds1 = pm.Dataset1D(D1[:, :, None], t1, p1, {"unitsT_ltx": "ps", "unitsL_ltx": "nm", "unitsL_lbl": "Wavelength"})
    ds1.gs_spectrum = gs1

    # Region 2: 20 probe pixels (cm^-1) -- shorter pixel vector tests blank padding
    t2 = np.concatenate([np.linspace(-0.5, 0.4, 8), np.geomspace(0.5, 250.0, 20)])
    p2 = np.linspace(1900.0, 2080.0, 20)
    C2 = model.concentrations(t2, taus=taus)
    S2 = np.column_stack([
        _gaussian_band(p2, 1955.0, 10.0, 1.4),
        _gaussian_band(p2, 2010.0, 10.0, 1.6),
    ])
    D2 = C2 @ S2.T + rng.normal(0.0, 0.01, (t2.size, p2.size))
    ds2 = pm.Dataset1D(D2[:, :, None], t2, p2, {"unitsT_ltx": "ps", "unitsL_ltx": "cm^{-1}", "unitsL_lbl": "Wavenumber"})

    fit = pr.fit_target_joint([ds1, ds2], scheme=scheme, taus=[2.0, 35.0], irf_fwhm=0.12, labels=["Reg1", "Reg2"])
    assert fit.converged

    # 1. Combined wide side-by-side CSV (30 rows in Reg1, 20 rows in Reg2 -> blank padded rows)
    wide_csv = fit.export_spectra(tmp_path / "joint_sas.csv", datasets=[ds1, ds2], recover_gsb=True)
    assert wide_csv.exists()
    lines = wide_csv.read_text(encoding="utf-8").splitlines()
    hdr = lines[0].split(",")
    assert any(h.startswith("[Reg1] Wavelength (nm)") for h in hdr)
    assert any(h.startswith("[Reg2] Wavenumber (cm-1)") for h in hdr)
    assert any("_abs" in h and h.startswith("[Reg1]") for h in hdr)
    assert len(lines) == 1 + p1.size  # header + longest block (30)
    n_cols_r1 = sum(1 for h in hdr if h.startswith("[Reg1]"))
    last_row_cells = lines[-1].split(",")
    assert len(last_row_cells) == len(hdr)
    assert all(cell != "" for cell in last_row_cells[:n_cols_r1])
    assert all(cell == "" for cell in last_row_cells[n_cols_r1:])

    # 2. Separate CSVs in folder and in .zip, plus offline LoadedJointFit export
    folder_paths = pr.export_spectra(fit, tmp_path / "sas_folder", datasets=[ds1, ds2], combined=False)
    assert isinstance(folder_paths, tuple) and len(folder_paths) == 2
    assert all(p.exists() for p in folder_paths)

    loaded = pr.load_fit(fit.save(tmp_path / "joint_sas.prfit"))
    zip_out = loaded.export_spectra(tmp_path / "sas_bundle.zip", as_zip=True)
    assert zip_out.exists()
    with zipfile.ZipFile(zip_out) as zf:
        names = zf.namelist()
        assert len(names) == 2 and all(n.endswith(".csv") for n in names)

    # 3. Side-by-side (horizontal), vertical, grid plotting on live & reopened LoadedJointFit
    axes_h = pr.plot_joint_spectra(fit, [ds1, ds2], layout="horizontal", sharey=True, single_legend=True, recover_gsb=True)
    assert len(axes_h) == 2
    assert axes_h[0].get_subplotspec().get_gridspec().get_geometry() == (1, 2)
    assert axes_h[0].get_legend() is not None and axes_h[1].get_legend() is None
    assert "Wavelength" in axes_h[0].get_xlabel()
    assert "Wavenumber" in axes_h[1].get_xlabel()
    assert axes_h[1].get_ylabel() == ""

    axes_v = loaded.plot_spectra(layout="vertical", single_legend=False)
    assert len(axes_v) == 2
    assert axes_v[0].get_subplotspec().get_gridspec().get_geometry() == (2, 1)
    assert axes_v[1].get_legend() is not None
    plt.close("all")


