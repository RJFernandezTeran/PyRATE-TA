"""Tests for the LDA session file (``.prlda``), the LDA export bundle and the LDA settings keys."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pyrate_ta.io import (
    LDA_FORMAT_VERSION,
    default_lda_session_path,
    export_lda_results,
    format_lda_report,
    load_lda,
    save_lda,
)
from pyrate_ta.results.lda_result import LDAResult


def _data(seed=0):
    rng = np.random.default_rng(seed)
    t = np.geomspace(0.01, 25.0, 30)
    ch = np.linspace(500.0, 600.0, 12)
    band = lambda c: np.exp(-((ch - c) ** 2) / (2 * 15.0**2))  # noqa: E731
    D = np.outer(np.exp(-t / 1.0), band(530) - band(570)) + np.outer(np.exp(-t / 6.0), band(540))
    sigma = 1e-3 * np.abs(D).max()
    return t, D + rng.normal(0, sigma, D.shape), sigma


def _solve(**kw):
    from pyrate_ta.fit.lda import solve_lda

    t, D, sigma = _data()
    kw.setdefault("delay_range", (0.0, 100.0))
    if kw.get("regulariser") == "maxent":
        kw.setdefault("sigma", sigma)
    return solve_lda(D, t, n_taus=40, tau_range=(0.05, 50.0), **kw)


@pytest.fixture(scope="module")
def maxent_result():
    res = _solve(regulariser="maxent", find_peaks=True, n_bootstraps=3)
    res.source = "C:/data/sample_run.pdat"
    return res


@pytest.fixture(scope="module")
def tikhonov_result():
    return _solve(find_peaks=True)


def _assert_same(a: LDAResult, b: LDAResult):
    for name in (
        "tau_grid",
        "S_map",
        "residuals",
        "t",
        "probe",
        "alphas",
        "gcv_scores",
        "l_curve_points",
        "bootstrap_std",
        "posterior_std",
        "log_evidence",
    ):
        x, y = getattr(a, name), getattr(b, name)
        if x is None:
            assert y is None, name
        else:
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=name)
    for name in (
        "alpha_opt",
        "penalty",
        "alpha_method",
        "irf_fwhm",
        "t0",
        "svd_components",
        "non_negative",
        "n_bootstraps",
        "regulariser",
        "nef",
        "maxent_prior",
        "sigma",
        "chi2_red",
        "entropy",
        "n_good",
        "convergence",
        "alpha_averaged",
        "source",
        "delay_range",
        "probe_range",
    ):
        assert getattr(a, name) == getattr(b, name), name
    assert a.peaks == b.peaks
    assert a.units == b.units


@pytest.mark.parametrize("which", ["maxent_result", "tikhonov_result"])
def test_session_round_trip(which, request, tmp_path):
    res = request.getfixturevalue(which)
    path = save_lda(tmp_path / "session", res)
    assert path.suffix == ".prlda"
    back = load_lda(path)
    assert isinstance(back, LDAResult)
    _assert_same(res, back)
    assert back.summary() == res.summary()
    assert back.citations() == res.citations()


def test_reopened_session_plots(maxent_result, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pyrate_ta.plot.lda import plot_evidence, plot_l_curve, plot_lda_map

    back = load_lda(save_lda(tmp_path / "s.prlda", maxent_result))
    plot_lda_map(back)
    fig, (a1, a2) = plt.subplots(1, 2)
    plot_l_curve(back, ax=a1)
    plot_evidence(back, ax=a2)
    plt.close("all")


def test_session_payload_is_plain_json(maxent_result, tmp_path):
    path = save_lda(tmp_path / "s.prlda", maxent_result)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
    assert meta["format_version"] == LDA_FORMAT_VERSION
    assert meta["regulariser"] == "maxent"
    assert meta["maxent_prior"] == "per_point"
    assert meta["result_class"] == "LDAResult"
    assert meta["source"] == "C:/data/sample_run.pdat"


def test_load_rejects_newer_format_and_non_lda(tmp_path):
    newer = tmp_path / "newer.prlda"
    with newer.open("wb") as fh:
        np.savez_compressed(
            fh,
            meta=json.dumps({"format_version": LDA_FORMAT_VERSION + 1, "alpha_opt": 1.0}),
            tau_grid=np.ones(3),
            S_map=np.ones((2, 3)),
        )
    with pytest.raises(ValueError, match="newer"):
        load_lda(newer)
    other = tmp_path / "other.prlda"
    with other.open("wb") as fh:
        np.savez_compressed(
            fh, meta=json.dumps({"format_version": 1, "alpha_opt": 1.0}), x=np.ones(2)
        )
    with pytest.raises(ValueError, match="not an LDA session"):
        load_lda(other)


def test_default_session_path(tmp_path):
    assert default_lda_session_path(tmp_path / "run7.pdat").name == "run7_LDA.prlda"
    assert default_lda_session_path(None, tmp_path) == tmp_path / "dataset_LDA.prlda"


def test_export_bundle_maxent(maxent_result, tmp_path):
    paths = export_lda_results(maxent_result, tmp_path, timestamp="20260101-000000")
    assert paths.map_pdat.name == "sample_run_LDA_map_20260101-000000.pdat"
    for p in paths:
        assert p is not None and p.exists() and p.stat().st_size > 0

    prof = np.loadtxt(paths.profile, delimiter=",", skiprows=1)
    assert prof.shape == (maxent_result.n_taus, 5)  # tau, A, D, bootstrap std, posterior std
    np.testing.assert_allclose(prof[:, 0], maxent_result.tau_grid)
    np.testing.assert_allclose(prof[:, 1], maxent_result.integrated_dynamics("abs"))
    header = paths.profile.read_text(encoding="utf-8").splitlines()[0]
    assert "bootstrap" in header and "posterior" in header

    scan = np.loadtxt(paths.scan, delimiter=",", skiprows=1)
    assert scan.shape == (maxent_result.alphas.size, 5)  # lambda, logchi2, log-S, GCV, log post
    head = paths.scan.read_text(encoding="utf-8").splitlines()[0]
    assert head.startswith("lambda") and "log posterior" in head

    summary = paths.summary.read_text(encoding="utf-8")
    assert "signed maximum entropy" in summary and "Hobson" in summary and "lambda" in summary
    assert "per grid point" in summary
    _assert_same(maxent_result, load_lda(paths.session))


def test_export_bundle_tikhonov_manual_without_scan(tmp_path):
    res = _solve(alpha=0.01)  # manual: Tikhonov still scans
    paths = export_lda_results(res, tmp_path, stem="x", include_session=False)
    assert paths.session is None
    assert paths.scan is not None and paths.scan.read_text().startswith("alpha")
    res_m = _solve(regulariser="maxent", alpha=100.0)  # manual MaxEnt: no scan at all
    paths_m = export_lda_results(res_m, tmp_path, stem="y")
    assert paths_m.scan is None
    assert "penalty" not in format_lda_report(res_m)
    assert "penalty d2" in format_lda_report(res)
    assert "Tikhonov" in format_lda_report(res)


def test_solve_lda_records_the_source(tmp_path):
    import pymorgan as pm

    t, D, _ = _data()
    ds = pm.Dataset1D(D[:, :, None], t, np.linspace(500, 600, D.shape[1]), {"unitsT_ltx": "ps"})
    res = _solve(regulariser="tikhonov")
    assert res.source is None  # plain arrays have no source
    pdat = tmp_path / "x.pdat"
    pm.export_pdat(ds, pdat)
    ds2 = pm.load_1D(pdat)
    from pyrate_ta.fit.lda import solve_lda

    res_ds = solve_lda(ds2, n_taus=20, tau_range=(0.05, 50.0), delay_range=(0.0, 100.0))
    assert Path(res_ds.source).name == "x.pdat"


# --------------------------------------------------------------------------- settings
def test_lda_settings_keys_and_coercion(tmp_path):
    import pyrate_ta as pr
    from pyrate_ta.settings import (
        LDARegulariser,
        Regularisation,
        get_settings,
        load_settings,
        set_settings,
    )

    s = pr.Settings()
    assert s.lda_regulariser == LDARegulariser.TIKHONOV
    assert s.lda_nef == 2.0 and s.lda_lambda == 100.0
    cfg = tmp_path / "settings.toml"
    cfg.write_text(
        '[lda]\nlda_regulariser = "MaxEnt"\nlda_regularisation = "Bayesian"\nlda_nef = 4.0\nlda_lambda = 250.0\n',
        encoding="utf-8",
    )
    previous = get_settings()
    try:
        loaded = load_settings(cfg)  # also makes them active: restore afterwards
    finally:
        set_settings(previous)
    assert loaded.lda_regulariser is LDARegulariser.MAXENT
    assert loaded.lda_regularisation is Regularisation.BAYESIAN
    assert loaded.lda_nef == 4.0 and loaded.lda_lambda == 250.0


def test_default_toml_lists_the_new_keys():
    from importlib.resources import files

    text = (files("pyrate_ta") / "settings.default.toml").read_text(encoding="utf-8")
    for key in (
        "lda_regulariser",
        "lda_lambda",
        "lda_nef",
        "lda_maxent_average",
        "lda_constant_offset",
        "lda_penalise_offset",
        "lda_cmap",
        "lda_n_contours",
        "lda_white_levels",
        "lda_contour_lines",
        "lda_contour_skip",
    ):
        assert f"\n{key} =" in text


def test_lda_session_roundtrip_and_export_with_constant_offset(tmp_path):
    res = _solve(regulariser="tikhonov", alpha=0.05, constant_offset=True, penalise_offset=False)
    assert res.constant_offset is True
    assert res.D_fit is not None and res.offset_spectrum is not None
    p = save_lda(tmp_path / "offset_session.prlda", res)
    loaded = load_lda(p)
    _assert_same(res, loaded)
    assert loaded.constant_offset is True and loaded.penalise_offset is False
    np.testing.assert_allclose(loaded.D_fit, res.D_fit)
    np.testing.assert_allclose(loaded.offset_spectrum, res.offset_spectrum)

    out_dir = tmp_path / "bundle"
    paths = export_lda_results(res, out_dir, stem="off", timestamp="20260101-000001")
    assert (out_dir / "off_LDA_offset_20260101-000001.csv").exists()
    assert paths.profile.exists() and "D_RMS" in paths.profile.read_text(encoding="utf-8").splitlines()[0]
