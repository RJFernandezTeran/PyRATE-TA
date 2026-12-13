"""Tests for constrained solves and physically consistent GSB / SE recovery."""

from __future__ import annotations

import numpy as np
import pymorgan as pm
import pytest

import pyrate_ta as pr
from pyrate_ta.fit.constrained import GSBConstraint, solve_amplitudes_constrained
from pyrate_ta.fit.groundstate import (
    compute_absolute_spectra,
    compute_max_gs_scale,
    compute_min_gs_scale,
    estimate_excitation_fraction,
    to_molar_extinction,
    to_stimulated_emission_basis,
)


def test_solve_amplitudes_constrained_nnls():
    """Test non-negative least squares constraint (lb=0)."""
    np.random.seed(42)
    t = np.linspace(0, 10, 50)
    C = np.column_stack([np.exp(-t / 2.0), np.exp(-t / 5.0)])
    S_true = np.array([[2.0, -1.5], [1.0, 0.5]])
    D = C @ S_true.T

    S_fit = solve_amplitudes_constrained(C, D, sign_mask=[1, 1])
    assert S_fit.shape == (2, 2)
    assert np.all(S_fit >= -1e-12)


def test_groundstate_min_scale_and_alias():
    """Test positivity lower bound a_min and backward-compatible a_max alias."""
    S_diff = np.array([[-1.0, 0.5], [-0.5, 1.0]])
    gs = np.array([1.0, 1.0])

    a_min = compute_min_gs_scale(S_diff, gs)
    assert np.isclose(a_min, 1.0)
    assert np.isclose(compute_max_gs_scale(S_diff, gs), a_min)

    S_abs, a, a_third = compute_absolute_spectra(S_diff, gs, gs_scale="auto")
    assert np.all(S_abs >= -1e-12)
    assert np.isclose(a, a_min)
    assert np.isclose(a_third, a_min)


def test_groundstate_zero_bleach_and_em_none():
    """Zero-bleach spectra give a_min == 0.0 and no bogus em_scale when em_spectrum is None."""
    probe = np.linspace(400, 600, 41)
    gs = np.exp(-0.5 * ((probe - 480.0) / 20.0) ** 2)
    S_diff = np.column_stack(
        [
            0.6 * np.exp(-0.5 * ((probe - 530.0) / 25.0) ** 2),
            0.4 * np.exp(-0.5 * ((probe - 560.0) / 25.0) ** 2),
        ]
    )

    assert compute_min_gs_scale(S_diff, gs) == 0.0
    res = compute_absolute_spectra(S_diff, gs_spectrum=gs, gs_scale="auto")
    assert res.em_scale is None
    assert res.has_em is False
    assert res.a_min == 0.0
    assert res.gs_scale == 0.0


def test_groundstate_tail_noise_immunity():
    """Weak spectral tails (~1e-6) with negative noise must not blow up a_min."""
    probe = np.linspace(400, 700, 61)
    gs = np.exp(-0.5 * ((probe - 450.0) / 20.0) ** 2)
    # True GSB scale 0.5, plus -0.02 negative offset/noise far in the tail (where gs ~ 1e-6)
    s_diff = 0.8 * np.exp(-0.5 * ((probe - 600.0) / 30.0) ** 2) - 0.5 * gs
    s_diff[-1] = -0.02
    assert gs[-1] < 1e-5

    a_min = compute_min_gs_scale(s_diff, gs)
    assert 0.45 <= a_min <= 0.6


def test_groundstate_custom_scale_and_stoichiometry_no_double_scaling():
    """Manual gs_scale and stoichiometry f=[1.0, 0.5] apply f once (no f^2 bug)."""
    S_diff = np.array([[-0.8, 0.4], [0.2, 0.5]])
    gs = np.array([1.0, 0.5])
    scale = 0.5

    S_abs, a, _ = compute_absolute_spectra(S_diff, gs, gs_scale=scale)
    assert a == 0.5
    assert np.allclose(S_abs[:, 0], S_diff[:, 0] + 0.5 * gs)
    assert np.allclose(S_abs[:, 1], S_diff[:, 1] + 0.5 * gs)

    # With GSB + SE and stoichiometry f=[1.0, 0.5], f must enter linearly
    probe = np.linspace(400, 700, 61)
    gs_full = np.exp(-0.5 * ((probe - 450.0) / 20.0) ** 2)
    em_full = np.exp(-0.5 * ((probe - 580.0) / 22.0) ** 2)
    S_diff2 = np.column_stack([-0.6 * gs_full - 0.3 * em_full, -0.3 * gs_full])

    res = compute_absolute_spectra(
        S_diff2,
        gs_spectrum=gs_full,
        em_spectrum=em_full,
        f=[1.0, 0.5],
        gs_scale=0.6,
        em_scale=[0.3, 0.0],
        apply_se_correction=False,
    )
    assert np.allclose(res.S_abs[:, 0], 0.0, atol=1e-12)
    assert np.allclose(res.S_abs[:, 1], 0.0, atol=1e-12)

    # Zero stoichiometry for a non-bleaching compartment leaves it untouched
    res_zero = compute_absolute_spectra(
        S_diff2,
        gs_spectrum=gs_full,
        f=[1.0, 0.0],
        gs_scale=0.6,
    )
    assert np.allclose(res_zero.gs_contrib[:, 1], 0.0)
    assert np.allclose(res_zero.S_abs[:, 1], S_diff2[:, 1])


def test_groundstate_shared_gsb_mass_conservation_with_se():
    """Shared GSB alpha is conserved across species even when ESA overlaps GSB in one species."""
    probe = np.linspace(400, 700, 81)
    gs = np.exp(-0.5 * ((probe - 460.0) / 20.0) ** 2)
    em = np.exp(-0.5 * ((probe - 590.0) / 22.0) ** 2)

    # Species 1 (e.g. S1): strong ESA overlapping 460 nm GSB + SE at 590 nm
    esa_1 = 0.7 * np.exp(-0.5 * ((probe - 470.0) / 25.0) ** 2)
    # Species 2 (e.g. T1): clean ESA at 640 nm (no overlap at 460 nm), no SE
    esa_2 = 0.8 * np.exp(-0.5 * ((probe - 640.0) / 25.0) ** 2)

    alpha_true = 0.65
    beta1_true = 0.45
    s_diff_1 = esa_1 - alpha_true * gs - beta1_true * em
    s_diff_2 = esa_2 - alpha_true * gs

    res = compute_absolute_spectra(
        np.column_stack([s_diff_1, s_diff_2]),
        gs_spectrum=gs,
        em_spectrum=em,
        gs_scale="auto",
        em_scale="auto",
        apply_se_correction=False,
        shared_gs=True,
    )
    # Single scalar shared alpha recovered accurately from species 2, preserving species 1 ESA!
    assert np.ndim(res.gs_scale) == 0
    assert np.isclose(res.gs_scale, alpha_true, atol=0.02)
    assert res.em_scale[0] > 0.35
    assert res.em_scale[1] < 0.02
    assert np.allclose(res.S_abs[:, 0], esa_1, atol=0.03)
    assert np.allclose(res.S_abs[:, 1], esa_2, atol=0.03)


def test_groundstate_emission_only_and_clipping_policy():
    """Unclipped default keeps small wing residuals; clip_negative=True clamps to >= 0."""
    probe = np.linspace(500, 700, 41)
    em = np.exp(-0.5 * ((probe - 580) / 20) ** 2)
    pure_esa = 0.5 * np.exp(-0.5 * ((probe - 650) / 25) ** 2)

    S_diff = (pure_esa - 0.4 * em)[:, None]

    res = compute_absolute_spectra(
        S_diff,
        gs_spectrum=None,
        em_spectrum=em,
        em_scale="auto",
    )
    assert np.isclose(res.em_scale, 0.4, atol=1e-3)
    assert np.all(res.S_abs >= -1e-4)
    assert np.all(res.bleach_spectra <= 1e-12)

    # Small negative noise outside active support is preserved when clip_negative=False
    S_noisy = S_diff.copy()
    S_noisy[0, 0] = -0.015
    res_unclipped = compute_absolute_spectra(S_noisy, em_spectrum=em, clip_negative=False)
    assert res_unclipped.S_abs[0, 0] < -0.01

    res_clipped = compute_absolute_spectra(S_noisy, em_spectrum=em, clip_negative=True)
    assert np.all(res_clipped.S_abs >= 0.0)


def test_stimulated_emission_unit_conversion():
    """probe_unit='nm' applies lambda^4 red-shift; 'cm^{-1}' applies nu^-2 shift."""
    probe_nm = np.linspace(450.0, 750.0, 121)
    em_nm = np.exp(-0.5 * ((probe_nm - 580.0) / 30.0) ** 2)

    se_nm, applied_nm = to_stimulated_emission_basis(em_nm, probe_nm, "nm")
    assert applied_nm is True
    assert probe_nm[np.argmax(se_nm)] > probe_nm[np.argmax(em_nm)]

    probe_cm = np.linspace(13000.0, 22000.0, 121)
    em_cm = np.exp(-0.5 * ((probe_cm - 17000.0) / 900.0) ** 2)
    se_cm, applied_cm = to_stimulated_emission_basis(em_cm, probe_cm, "cm^{-1}")
    assert applied_cm is True
    assert probe_cm[np.argmax(se_cm)] < probe_cm[np.argmax(em_cm)]

    # Unrecognised unit or disabled correction returns unmodified copy
    se_none, applied_none = to_stimulated_emission_basis(em_nm, probe_nm, None)
    assert applied_none is False
    assert np.allclose(se_none, em_nm)


def test_smoothness_dip_cancellation_with_overlapping_esa():
    """method='smoothness' recovers alpha even when positive ESA keeps S_diff > 0 everywhere."""
    probe = np.linspace(400, 700, 121)
    gs = np.exp(-0.5 * ((probe - 500.0) / 18.0) ** 2)
    # Broad flat-ish ESA > alpha * gs everywhere -> S_diff is strictly positive!
    broad_esa = 1.2 * np.exp(-0.5 * ((probe - 520.0) / 90.0) ** 2)
    alpha_true = 0.55
    S_diff = (broad_esa - alpha_true * gs)[:, None]
    assert np.min(S_diff) > 0.0

    res_pos = compute_absolute_spectra(S_diff, gs_spectrum=gs, method="positivity")
    assert res_pos.gs_scale == 0.0  # positivity alone sees no negative dip

    res_smooth = compute_absolute_spectra(S_diff, gs_spectrum=gs, method="smoothness")
    assert np.isclose(res_smooth.gs_scale, alpha_true, atol=0.03)
    assert np.allclose(res_smooth.S_abs[:, 0], broad_esa, atol=0.04)


def test_parallel_das_rejected_unless_allowed():
    """GSB/SE recovery refuses Parallel (DAS) unless allow_das=True."""
    S_diff = np.array([[-0.5, 0.3], [0.1, -0.2]])
    gs = np.array([1.0, 0.5])

    with pytest.raises(ValueError, match="Parallel DAS"):
        compute_absolute_spectra(S_diff, gs_spectrum=gs, model_type="Parallel")

    res = compute_absolute_spectra(S_diff, gs_spectrum=gs, model_type="Parallel", allow_das=True)
    assert res.gs_scale > 0.0


def test_actinometry_and_molar_extinction_helpers():
    """Actinometry excitation fraction and molar extinction conversion round-trip."""
    act = estimate_excitation_fraction(
        pulse_energy_uJ=1.0,
        pump_wavelength_nm=500.0,
        beam_fwhm_um=200.0,
        absorbance_at_pump=0.3,
        path_length_cm=0.2,
        epsilon_pump_M_cm=15000.0,
    )
    assert 0.0 < act["alpha"] < 1.0
    assert np.isclose(act["alpha_mOD"], 1000.0 * act["alpha"])
    assert np.isclose(act["c0_M"], 0.3 / (15000.0 * 0.2))

    # Round-trip molar extinction from recovered S_abs
    eps_true = np.array([[10000.0, 20000.0], [5000.0, 8000.0]])
    S_abs = act["alpha"] * act["c0_M"] * 0.2 * 1000.0 * eps_true  # in mOD
    eps_rec = to_molar_extinction(
        S_abs,
        gs_scale=act["alpha"],
        concentration_M=act["c0_M"],
        path_length_cm=0.2,
        signal_unit="mOD",
    )
    assert np.allclose(eps_rec, eps_true)


def test_in_fit_gsb_constraint_and_coherent_artifact():
    """In-fit constrain_esa_positive enforces S_ESA >= 0 during optimisation and skips artifact cols."""
    t = np.concatenate([np.linspace(-1.0, 0.5, 12), np.geomspace(0.6, 500.0, 70)])
    probe = np.linspace(430.0, 650.0, 45)
    gs = np.exp(-0.5 * ((probe - 480.0) / 20.0) ** 2)
    esa_1 = 0.8 * np.exp(-0.5 * ((probe - 550.0) / 24.0) ** 2)
    esa_2 = 0.6 * np.exp(-0.5 * ((probe - 600.0) / 24.0) ** 2)
    alpha_true = 0.5

    model = pr.make_model("Sequential", 2, irf_fwhm=0.2, coherent_artifact=True)
    C = model.concentrations(t, taus=[5.0, 80.0])
    S_kin_true = np.column_stack([esa_1 - alpha_true * gs, esa_2 - alpha_true * gs])
    S_art_true = np.column_stack(
        [
            0.2 * np.exp(-0.5 * ((probe - 510.0) / 30.0) ** 2),
            -0.15 * np.exp(-0.5 * ((probe - 520.0) / 25.0) ** 2),
            0.1 * np.exp(-0.5 * ((probe - 500.0) / 20.0) ** 2),
        ]
    )
    D = C @ np.hstack([S_kin_true, S_art_true]).T
    ds = pm.Dataset1D(D[:, :, None], t, probe, {"unitsL_ltx": "nm", "unitsT_ltx": "ps"})

    fit = pr.fit_global(
        ds,
        taus=[3.0, 60.0],
        irf_fwhm=0.2,
        coherent_artifact=True,
        model_type="Sequential",
        ground_state=gs,
        gs_scale=alpha_true,
        constrain_esa_positive=True,
    )
    assert fit.converged
    assert np.allclose(fit.taus, [5.0, 80.0], rtol=1e-3)
    assert fit.S_abs is not None
    assert fit.S_abs.shape == (probe.size, 2)  # kinetic columns only, never artifact columns
    assert np.all(fit.S_abs >= -1e-10)
    assert np.allclose(fit.S_abs[:, 0], esa_1, atol=1e-3)
    assert np.allclose(fit.S_abs[:, 1], esa_2, atol=1e-3)

    # Validation guard: auto gs_scale with constrain_esa_positive=True must raise
    with pytest.raises(ValueError, match="fixed numeric scalar gs_scale"):
        pr.fit_global(
            ds,
            taus=[3.0, 60.0],
            model_type="Sequential",
            ground_state=gs,
            gs_scale="auto",
            constrain_esa_positive=True,
        )

    assert GSBConstraint(gs_spectrum=gs, alpha=alpha_true).alpha == alpha_true
