"""Tests for the sign-unrestricted MaxEnt building blocks (``pyrate_ta.fit.maxent``)."""

from __future__ import annotations

import numpy as np
import pytest

from pyrate_ta.fit import maxent as me


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _small_problem(seed=0, nd=15, nk=30, nv=3, noise=1e-3, nef=1.0):
    rng = np.random.default_rng(seed)
    t = np.geomspace(0.05, 20.0, nd)
    tau = np.geomspace(0.1, 30.0, nk)
    A = np.exp(-t[:, None] / tau[None, :])
    true = np.zeros((nk, nv))
    true[8, :] = [1.0, -0.5, 0.2][:nv]
    true[20, :] = [0.3, 0.8, -1.0][:nv]
    D = A @ true + rng.normal(0, noise, (nd, nv))
    m = me.default_prior(D, nef)
    prob = me.prepare_problem(A, D, m, weights=np.full(nd, 1.0 / noise), rcond=1e-13)
    return prob, A, D, true


# ---------------------------------------------------------------------------
# entropy
# ---------------------------------------------------------------------------
def test_entropy_gradient_and_curvature_finite_differences():
    rng = np.random.default_rng(1)
    h = rng.normal(0, 1.5, 12)
    m = rng.uniform(0.05, 0.5, 12)
    eps = 1e-6
    g = me.entropy_grad(h, m)
    psi = me.entropy_psi(h, m)
    for i in range(h.size):
        e = np.zeros_like(h)
        e[i] = eps
        fd = (me.entropy_s1(h + e, m) - me.entropy_s1(h - e, m)) / (2 * eps)
        assert fd == pytest.approx(g[i], rel=1e-6, abs=1e-8)
        fd2 = (me.entropy_grad(h + e, m)[i] - me.entropy_grad(h - e, m)[i]) / (2 * eps)
        assert fd2 == pytest.approx(-1.0 / psi[i], rel=1e-6)


def test_entropy_maximum_is_zero_at_h0_and_symmetric():
    m = np.array([0.1, 1.0, 3.0])
    assert me.entropy_s1(np.zeros(3), m) == pytest.approx(0.0, abs=1e-14)
    h = np.array([0.4, -2.0, 1.1])
    assert me.entropy_s1(h, m) == pytest.approx(me.entropy_s1(-h, m))
    assert me.entropy_s1(h, m) < 0.0


def test_entropy_matches_two_population_form():
    """S(h) must equal the sum of the two positive Shannon entropies at f g = m^2 (HL eq. 4)."""
    h = np.array([0.7, -0.3, 1.9])
    m = np.array([0.2, 0.5, 0.1])
    psi = np.sqrt(h**2 + 4 * m**2)
    f, g = 0.5 * (psi + h), 0.5 * (psi - h)
    two = np.sum(f - m - f * np.log(f / m)) + np.sum(g - m - g * np.log(g / m))
    assert me.entropy_s1(h, m) == pytest.approx(two, rel=1e-12)


def test_default_prior_per_probe_and_nef():
    D = np.array([[1.0, -4.0], [0.5, 2.0], [0.2, 0.0]])
    m0 = me.default_prior(D, nef=0.0)
    assert m0 == pytest.approx([1.0 - 0.2, 2.0 - (-4.0)])
    assert me.default_prior(D, nef=2.0) == pytest.approx(m0 * 1e-2)
    assert me.default_prior(D, nef=2.0, n_points=50) == pytest.approx(m0 * 1e-2 / 50)
    assert np.all(me.default_prior(np.zeros((4, 2))) > 0)


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [1e-2, 1.0, 50.0])
def test_solution_satisfies_dense_optimality_condition(alpha):
    """grad(L - alpha S) = 0 evaluated with dense algebra, independent of the singular-space code.

    The problem is strictly convex, so a stationary point is *the* solution.  The
    gradient is compared with the size of its two terms (the solution itself is
    ill-conditioned: strongly constrained directions pin ``h`` far more tightly than
    the gradient test can resolve).
    """
    prob, *_ = _small_problem()
    sol = me.solve(prob, alpha, tol_t=1e-9, maxiter=500)
    assert sol.converged.all()
    for j in range(prob.nv):
        h, m = sol.h[:, j], prob.m[:, j]
        gL = prob.Tw.T @ (prob.Tw @ h - prob.dw[:, j])
        gS = alpha * np.arcsinh(h / (2 * m))
        scale = np.linalg.norm(prob.Tw.T @ prob.dw[:, j]) + np.linalg.norm(gS)
        assert np.linalg.norm(gL + gS) < 1e-9 * scale


def test_woodbury_newton_step_equals_dense_solve():
    prob, *_ = _small_problem()
    rng = np.random.default_rng(3)
    h = rng.normal(0, 0.05, (prob.nk, prob.nv))
    alpha = 0.7
    psi, _, _, _, _, grad = me._state(prob, alpha, h)
    dh = me._newton_step(prob, alpha, psi, grad)
    for j in range(prob.nv):
        H = prob.Tw.T @ prob.Tw + alpha * np.diag(1.0 / psi[:, j])
        np.testing.assert_allclose(dh[:, j], -np.linalg.solve(H, grad[:, j]), rtol=1e-6, atol=1e-10)


def test_large_alpha_returns_the_prior_default_zero():
    prob, *_ = _small_problem()
    alpha = 1e12
    sol = me.solve(prob, alpha)
    bound = 10 * np.max(np.abs(prob.Tw.T @ prob.dw)) / alpha
    assert np.max(np.abs(sol.h)) < bound
    assert bound < 1e-3 * np.max(prob.m)


def test_signed_amplitudes_recovered():
    prob, _, _, true = _small_problem(noise=1e-4, nef=2.0)
    sol = me.solve(prob, 1e-2, tol_t=1e-6, maxiter=500)
    assert sol.converged.all()
    # lifetime peaks sit at the right grid index with the right sign (band area over +-2 cells)
    for j in range(prob.nv):
        area = np.convolve(sol.h[:, j], np.ones(5), mode="same")
        for k in (8, 20):
            assert np.sign(area[k]) == np.sign(true[k, j])


# ---------------------------------------------------------------------------
# evidence
# ---------------------------------------------------------------------------
def test_mu_equals_dense_eigenvalues():
    prob, *_ = _small_problem()
    sol = me.solve(prob, 0.5, tol_t=1e-9)
    mu = me.eigenvalues_mu(prob, sol)
    for j in range(prob.nv):
        P = np.sqrt(sol.psi[:, j])
        dense = np.linalg.eigvalsh((P[:, None] * (prob.Tw.T @ prob.Tw)) * P[None, :])
        dense = np.sort(dense[dense > 1e-9 * dense.max()])[::-1]
        got = np.sort(mu[j][mu[j] > 1e-9 * mu[j].max()])[::-1]
        np.testing.assert_allclose(got, dense[: got.size], rtol=1e-6)


def test_covariance_equals_dense_inverse():
    prob, *_ = _small_problem()
    sol = me.solve(prob, 0.5, tol_t=1e-9)
    diag_all = me.covariance_diag(prob, sol)
    assert diag_all.shape == (prob.nk, prob.nv)
    for j in range(prob.nv):
        H = prob.Tw.T @ prob.Tw + 0.5 * np.diag(1.0 / sol.psi[:, j])
        cov = me.covariance(prob, sol, j)
        np.testing.assert_allclose(
            cov, np.linalg.inv(H), rtol=1e-5, atol=1e-8 * np.abs(np.linalg.inv(H)).max()
        )
        np.testing.assert_allclose(diag_all[:, j], np.diag(cov), rtol=1e-6)


def test_average_over_alpha_bryan(lk06_scan):
    prob, scan, *_ = lk06_scan
    h_bar, weights, alpha_mean = me.average_over_alpha(scan)
    assert h_bar.shape == (prob.nk, prob.nv)
    assert np.all(weights >= 0) and weights.sum() == pytest.approx(1.0)
    a_mode = me.select_alpha(scan, "bayes")
    assert 1.0 / 1.5 < alpha_mean / a_mode < 1.5
    sol_mode = me.solve(prob, a_mode, tol_t=1e-6, maxiter=500)
    rel_diff = np.linalg.norm(h_bar - sol_mode.h) / np.linalg.norm(sol_mode.h)
    assert rel_diff < 0.2

    scan_no_sols = me.AlphaScan(
        alphas=scan.alphas,
        S=scan.S,
        L=scan.L,
        n_good=scan.n_good,
        log_post=scan.log_post,
        t_max=scan.t_max,
        n_unconverged=scan.n_unconverged,
        solutions=None,
    )
    with pytest.raises(ValueError, match="keep_solutions=True"):
        me.average_over_alpha(scan_no_sols)


def test_log_evidence_derivative_matches_bryan_eq25():
    """d log p / d log alpha = N_g/2 - (alpha/2) sum (dmu/dalpha)/(alpha+mu) + alpha S (no prior)."""
    prob, *_ = _small_problem()
    a0, d = 0.8, 1e-3

    def at(a):
        sol = me.solve(prob, a, tol_t=1e-12, maxiter=1000)
        ev = me.evidence(prob, sol)
        return sol, ev

    sol0, ev0 = at(a0)
    _, evp = at(a0 * np.exp(d))
    _, evm = at(a0 * np.exp(-d))
    fd = (evp["log_evidence_col"].sum() - evm["log_evidence_col"].sum()) / (2 * d)
    dmu = (evp["mu"] - evm["mu"]) / (a0 * (np.exp(d) - np.exp(-d)))
    mu = ev0["mu"]
    formula = 0.5 * ev0["n_good"].sum() - 0.5 * a0 * np.sum(dmu / (a0 + mu)) + a0 * sol0.S.sum()
    assert fd == pytest.approx(formula, rel=2e-4)


# ---------------------------------------------------------------------------
# end-to-end on the Lorenz-Fonfria & Kandori (2006) synthetic example
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lk06_scan():
    rng = np.random.default_rng(0)
    t = np.geomspace(0.004, 25, 39)
    ch = np.linspace(1, 100, 40)

    def band(c, w=20.0):
        return np.exp(-4 * np.log(2) * (ch - c) ** 2 / w**2) / (w * 1.064)

    D = np.outer(np.exp(-t / 1.0), band(35) - band(65)) + np.outer(
        np.exp(-t / 5.62), band(35) + band(65)
    )
    sigma = 1e-3 * np.abs(D).max()
    Dn = D + rng.normal(0, sigma, D.shape)
    logtau = np.linspace(-1, 1.7, 81)
    A = np.exp(-t[:, None] / 10 ** logtau[None, :])
    prob = me.prepare_problem(
        A, Dn, me.default_prior(Dn, 2.0), weights=np.full(t.size, 1.0 / sigma)
    )
    scan = me.scan_alpha(prob, np.geomspace(1e-2, 1e6, 36), keep_solutions=True)
    return prob, scan, logtau, ch


def test_lk06_bayesian_alpha_is_sensible(lk06_scan):
    prob, scan, *_ = lk06_scan
    a_bayes = me.select_alpha(scan, "bayes")
    a_chi2 = me.select_alpha(scan, "chi2", n_data=prob.n_data)
    a_gull = me.select_alpha(scan, "gull")
    # chi2 criterion over-smooths (larger alpha); Bayesian fits closer, chi2 < N_data
    assert a_bayes < a_chi2
    assert 0.3 < a_gull / a_bayes < 3.0
    i = int(np.argmin(np.abs(scan.alphas - a_bayes)))
    assert 2 * scan.L[i] < prob.n_data
    assert scan.n_unconverged[scan.alphas >= 1e-1].sum() == 0


def test_lk06_recovers_decay_rates_and_signs(lk06_scan):
    prob, scan, logtau, ch = lk06_scan
    a_bayes = me.select_alpha(scan, "bayes")
    sol = me.solve(prob, a_bayes, tol_t=1e-6, maxiter=500)
    assert sol.converged.all()
    glob = np.sum(np.abs(sol.h), axis=1)
    from scipy.signal import find_peaks

    pk, _ = find_peaks(glob, height=0.2 * glob.max())
    found = np.sort(logtau[pk])
    assert any(abs(x - 0.0) < 0.15 for x in found)
    assert any(abs(x - np.log10(5.62)) < 0.15 for x in found)
    # fast component: positive amplitude at channel 35, negative (rise) at channel 65
    i_fast = int(np.argmin(np.abs(logtau - 0.0)))
    w = slice(max(i_fast - 4, 0), i_fast + 5)
    c35 = int(np.argmin(np.abs(ch - 35)))
    c65 = int(np.argmin(np.abs(ch - 65)))
    assert sol.h[w, c35].sum() > 0
    assert sol.h[w, c65].sum() < 0


# ---------------------------------------------------------------------------
# alpha scan, selectors, noise level
# ---------------------------------------------------------------------------
def _lk06_data(seed=0, rel_noise=1e-3):
    rng = np.random.default_rng(seed)
    t = np.geomspace(0.004, 25, 39)
    ch = np.linspace(1, 100, 40)

    def band(c, w=20.0):
        return np.exp(-4 * np.log(2) * (ch - c) ** 2 / w**2) / (w * 1.064)

    D = np.outer(np.exp(-t / 1.0), band(35) - band(65)) + np.outer(
        np.exp(-t / 5.62), band(35) + band(65)
    )
    sigma = rel_noise * np.abs(D).max()
    return t, ch, D + rng.normal(0, sigma, D.shape), sigma


def test_auto_scan_brackets_the_posterior_peak(lk06_scan):
    _, scan, *_ = lk06_scan
    auto = me.scan_alpha(lk06_scan[0])
    i = int(np.argmax(auto.log_post))
    assert 0 < i < auto.alphas.size - 1  # interior maximum
    assert np.all(np.diff(auto.alphas) > 0)
    assert auto.alphas[-1] / auto.alphas[0] > 10**2
    a_auto = me.select_alpha(auto, "bayes")
    a_fixed = me.select_alpha(scan, "bayes")
    assert a_auto == pytest.approx(a_fixed, rel=0.15)


def test_selector_ordering_follows_lk07(lk06_scan):
    """LK07 (Fig. 7): chi2 over-smooths; Bayes, L-curve and GCV agree within ~1 decade."""
    prob, *_ = lk06_scan
    scan = me.scan_alpha(prob)
    n = prob.n_data
    a = {m: me.select_alpha(scan, m, n_data=n) for m in ("bayes", "lcurve", "gcv", "chi2")}
    assert a["chi2"] > a["bayes"]
    for m in ("lcurve", "gcv"):
        assert abs(np.log10(a[m] / a["bayes"])) < 1.0
    g = me.gcv_scores(scan, n)
    assert np.all(np.isfinite(g)) and np.all(g > 0)


def test_estimate_noise_baseline_and_singular_values():
    rng = np.random.default_rng(5)
    nd, nv, sigma = 60, 80, 0.02
    t = np.linspace(-1, 5, nd)
    signal = (
        np.outer(np.exp(-np.clip(t, 0, None)), np.sin(np.linspace(0, 3, nv))) * (t > 0)[:, None]
    )
    D = signal + rng.normal(0, sigma, (nd, nv))
    assert me.estimate_noise(D, t, t0=0.0) == pytest.approx(sigma, rel=0.1)
    assert me.estimate_noise(D) == pytest.approx(sigma, rel=0.2)


def test_noise_response_matches_finite_difference():
    prob, A, D, _ = _small_problem(noise=1e-3, nef=1.0)
    alpha = 0.5
    sol = me.solve(prob, alpha, tol_t=1e-12, maxiter=1000)
    G = me.noise_response(prob, sol)
    rng = np.random.default_rng(9)
    dd = rng.normal(0, 1.0, prob.dw.shape)  # perturbation of the weighted data
    lin = np.einsum("jkd,dj->kj", G, dd)
    errs = []
    for eps in (0.2, 0.05):  # perturbation in units of the noise; central differences
        hs = []
        for sgn in (+1, -1):
            p2 = me.prepare_problem(
                A, D + sgn * eps * dd * 1e-3, prob.m, weights=np.full(A.shape[0], 1e3), rcond=1e-13
            )
            hs.append(me.solve(p2, alpha, h0=sol.h, tol_t=1e-12, maxiter=1000).h)
        fd = (hs[0] - hs[1]) / (2 * eps)
        errs.append(np.linalg.norm(fd - lin) / np.linalg.norm(lin))
    assert errs[1] < 0.02
    assert errs[1] <= errs[0] * 1.05  # converges as the step shrinks


# ---------------------------------------------------------------------------
# solve_lda(regulariser="maxent")
# ---------------------------------------------------------------------------
def _solve(*args, **kwargs):
    """``solve_lda`` with the whole delay axis (the global default time limits would trim it)."""
    from pyrate_ta.fit.lda import solve_lda

    kwargs.setdefault("delay_range", (0.0, 100.0))
    return solve_lda(*args, **kwargs)


@pytest.fixture(scope="module")
def lda_maxent():
    t, ch, Dn, sigma = _lk06_data()
    res = _solve(
        Dn, t, n_taus=81, tau_range=(0.1, 50.0), regulariser="maxent", sigma=sigma, find_peaks=True
    )
    return res, Dn, t, ch, sigma


def test_solve_lda_maxent_recovers_components(lda_maxent):
    res, _, _, ch, _ = lda_maxent
    assert res.regulariser == "maxent"
    assert res.alpha_method == "chi2"
    assert res.S_map.shape == (40, 81)
    assert res.convergence <= 1e-4
    logtau = np.log10(res.tau_grid)
    glob = np.sum(np.abs(res.S_map), axis=0)
    from scipy.signal import find_peaks

    pk, _ = find_peaks(glob, height=0.2 * glob.max())
    found = logtau[pk]
    assert any(abs(x - 0.0) < 0.15 for x in found)
    assert any(abs(x - np.log10(5.62)) < 0.15 for x in found)
    i = int(np.argmin(np.abs(logtau)))
    c35, c65 = int(np.argmin(np.abs(ch - 35))), int(np.argmin(np.abs(ch - 65)))
    assert res.S_map[c35, i - 4 : i + 5].sum() > 0
    assert res.S_map[c65, i - 4 : i + 5].sum() < 0


def test_solve_lda_maxent_result_fields(lda_maxent):
    res, Dn, _, _, sigma = lda_maxent
    assert res.sigma == pytest.approx(sigma)
    assert res.nef == 2.0
    assert res.entropy < 0
    assert 0.3 < res.chi2_red < 1.2
    assert res.residuals.shape == Dn.shape
    assert res.alphas.shape == res.gcv_scores.shape == res.log_evidence.shape
    assert res.l_curve_points.shape == (res.alphas.size, 2)
    assert res.alphas.min() < res.alpha_opt < res.alphas.max()
    assert "MaxEnt" in res.summary()
    assert any("Hobson" in c for c in res.citations())
    assert len(res.peaks) >= 2


@pytest.mark.parametrize("method", ["bayes", "lcurve", "gcv", "chi2", "gull"])
def test_solve_lda_maxent_alpha_methods(method):
    t, _, Dn, sigma = _lk06_data()
    res = _solve(
        Dn,
        t,
        n_taus=61,
        tau_range=(0.1, 50.0),
        regulariser="maxent",
        sigma=sigma,
        alpha_method=method,
    )
    assert res.alpha_method == method
    assert np.isfinite(res.alpha_opt) and res.alpha_opt > 0


def test_solve_lda_maxent_manual_lambda_and_noise_estimate():
    t, _, Dn, sigma = _lk06_data()
    res = _solve(Dn, t, n_taus=61, tau_range=(0.1, 50.0), regulariser="maxent", alpha=100.0)
    assert res.alpha_method == "manual"
    assert res.alpha_opt == pytest.approx(100.0)
    assert res.alphas is None
    assert res.sigma == pytest.approx(sigma, rel=0.2)


def test_solve_lda_maxent_coherent_artifact_bootstrap_and_progress():
    t, _, Dn, sigma = _lk06_data()
    msgs = []
    res = _solve(
        Dn,
        t,
        n_taus=61,
        tau_range=(0.1, 50.0),
        regulariser="maxent",
        sigma=sigma,
        coherent_artifact=True,
        irf_fwhm=0.01,
        n_bootstraps=5,
        callback=lambda k, n, m: msgs.append((k, n, m)),
    )
    assert res.bootstrap_std.shape == (61,)
    assert np.all(res.bootstrap_std >= 0) and res.bootstrap_std.max() > 0
    assert msgs and all(n == 100 and 0 <= k <= 100 for k, n, _ in msgs)


def test_solve_lda_maxent_validation():
    t, _, Dn, sigma = _lk06_data()
    with pytest.raises(ValueError, match="non_negative"):
        _solve(Dn, t, regulariser="maxent", sigma=sigma, non_negative=True)
    with pytest.raises(ValueError, match="alpha_method"):
        _solve(Dn, t, regulariser="maxent", sigma=sigma, alpha_method="nonsense")
    with pytest.raises(ValueError, match="regulariser"):
        _solve(Dn, t, regulariser="bogus")
    with pytest.raises(ValueError, match="only available"):
        _solve(Dn, t, alpha_method="bayes")
    with pytest.raises(ValueError, match="nef"):
        _solve(Dn, t, regulariser="maxent", sigma=sigma, nef=20)


def test_solve_lda_default_is_still_tikhonov():
    t, _, Dn, _ = _lk06_data()
    res = _solve(Dn, t, n_taus=30)
    assert res.regulariser == "tikhonov"
    assert res.alpha_method == "lcurve"
    assert res.penalty == "d2"


def test_solve_lda_maxent_averaging_and_posterior_std():
    t, _, Dn, sigma = _lk06_data()
    res = _solve(
        Dn,
        t,
        n_taus=61,
        tau_range=(0.1, 50.0),
        regulariser="maxent",
        sigma=sigma,
        maxent_average=True,
    )
    assert res.alpha_averaged is True
    assert np.all(np.isfinite(res.S_map))
    assert 0.3 < res.chi2_red < 1.2
    assert "averaged over the lambda posterior" in res.summary()
    assert res.posterior_std is not None and res.posterior_std.shape == (61,)
    assert np.all(res.posterior_std >= 0) and res.posterior_std.max() > 0

    with pytest.raises(ValueError, match="bayes"):
        _solve(
            Dn,
            t,
            n_taus=40,
            regulariser="maxent",
            sigma=sigma,
            alpha_method="lcurve",
            maxent_average=True,
        )


def test_solve_lda_maxent_grid_invariance():
    t, _, Dn, sigma = _lk06_data()
    res_20 = _solve(
        Dn,
        t,
        points_per_decade=20,
        tau_range=(0.1, 50.0),
        regulariser="maxent",
        sigma=sigma,
        find_peaks=True,
    )
    res_40 = _solve(
        Dn,
        t,
        points_per_decade=40,
        tau_range=(0.1, 50.0),
        regulariser="maxent",
        sigma=sigma,
        find_peaks=True,
    )
    assert res_20.maxent_prior == "per_point" and res_40.maxent_prior == "per_point"
    assert abs(np.log10(res_20.alpha_opt) - np.log10(res_40.alpha_opt)) < 0.05
    pks_20 = sorted(np.log10(p["tau"]) for p in res_20.peaks)
    pks_40 = sorted(np.log10(p["tau"]) for p in res_40.peaks)
    assert len(pks_20) == len(pks_40) >= 2
    assert np.allclose(pks_20, pks_40, atol=0.05)


def test_solve_lda_maxent_prior_modes_and_validation():
    t, _, Dn, sigma = _lk06_data()
    res_leg = _solve(
        Dn,
        t,
        n_taus=61,
        tau_range=(0.1, 50.0),
        regulariser="maxent",
        sigma=sigma,
        maxent_prior="per_probe",
    )
    assert res_leg.maxent_prior == "per_probe"
    assert "prior=per_probe" in res_leg.summary()
    with pytest.raises(ValueError, match="maxent_prior"):
        _solve(Dn, t, n_taus=30, regulariser="maxent", maxent_prior="bad")


def test_monte_carlo_error_estimates():
    rng = np.random.default_rng(7)
    nd, nk, nv, noise, alpha = 15, 30, 2, 1e-3, 0.5
    t = np.geomspace(0.05, 20.0, nd)
    tau = np.geomspace(0.1, 30.0, nk)
    A = np.exp(-t[:, None] / tau[None, :])
    true = np.zeros((nk, nv))
    true[8, :] = [1.0, -0.5]
    true[20, :] = [0.3, 0.8]
    D0 = A @ true
    m = me.default_prior(D0, 1.0)
    w = np.full(nd, 1.0 / noise)
    prob0 = me.prepare_problem(A, D0, m, weights=w, rcond=1e-13)
    sol0 = me.solve(prob0, alpha, tol_t=1e-10, maxiter=500)
    G = me.noise_response(prob0, sol0)
    pred_std = np.sqrt(np.sum(G * G, axis=2)).T
    post_var = me.covariance_diag(prob0, sol0)

    hs = []
    for _ in range(300):
        D_i = D0 + rng.normal(0.0, noise, (nd, nv))
        p_i = me.prepare_problem(A, D_i, m, weights=w, rcond=1e-13)
        s_i = me.solve(p_i, alpha, h0=sol0.h, tol_t=1e-10, maxiter=500)
        hs.append(s_i.h)
    mc_var = np.var(np.asarray(hs), axis=0)
    mc_std = np.sqrt(mc_var)

    mask = pred_std > 0.01 * pred_std.max()
    ratio_sampling = float(np.median(mc_std[mask] / pred_std[mask]))
    ratio_post = float(np.median(post_var[mask] / mc_var[mask]))
    assert 0.8 <= ratio_sampling <= 1.25
    assert ratio_post >= 0.9


def test_monte_carlo_bootstrap_lk06():
    A_maps = []
    boot_stds = []
    for seed in range(25):
        t, _, Dn, sigma = _lk06_data(seed=seed)
        res = _solve(
            Dn,
            t,
            n_taus=61,
            tau_range=(0.1, 50.0),
            regulariser="maxent",
            sigma=sigma,
            alpha=150.0,
            n_bootstraps=100,
        )
        A_maps.append(np.sum(np.abs(res.S_map), axis=0))
        boot_stds.append(res.bootstrap_std)
    mc_std = np.std(np.asarray(A_maps), axis=0)
    boot_med = np.median(np.asarray(boot_stds), axis=0)
    mask = mc_std > 0.05 * mc_std.max()
    ratio = float(np.median(boot_med[mask] / mc_std[mask]))
    assert 0.4 <= ratio <= 2.5


def test_solve_lda_maxent_constant_offset_unpenalised_vs_penalised():
    import pymorgan as pm

    rng = np.random.default_rng(7)
    t = np.geomspace(0.05, 50.0, 90)
    ch = np.linspace(500.0, 620.0, 12)
    a0_true = np.cos(np.linspace(0.0, np.pi, ch.size)) * 0.6
    s1 = np.exp(-((ch - 540.0) ** 2) / (2 * 14.0**2))
    D_clean = np.outer(np.exp(-t / 2.5), s1) + a0_true[None, :] * (t > 0)[:, None]
    sigma = 5e-3
    Dn = D_clean + rng.normal(0.0, sigma, D_clean.shape)
    ds = pm.Dataset1D(Dn[:, :, None], t, ch, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})

    res_free = _solve(
        ds,
        n_taus=41,
        tau_range=(0.1, 40.0),
        regulariser="maxent",
        alpha_method="chi2",
        sigma=sigma,
        constant_offset=True,
        penalise_offset=False,
    )
    assert res_free.constant_offset is True
    assert res_free.penalise_offset is False
    assert res_free.offset_spectrum is not None
    assert res_free.D_fit is not None and res_free.D_fit.shape == Dn.shape
    np.testing.assert_allclose(res_free.offset_spectrum, a0_true, atol=0.05)

    res_pen = _solve(
        ds,
        n_taus=41,
        tau_range=(0.1, 40.0),
        regulariser="maxent",
        alpha_method="chi2",
        sigma=sigma,
        constant_offset=True,
        penalise_offset=True,
    )
    assert res_pen.penalise_offset is True
    assert res_pen.offset_spectrum is not None
    assert np.linalg.norm(res_pen.offset_spectrum - res_free.offset_spectrum) > 0


def test_solve_lda_maxent_pre_t0_noise_preserved_when_delay_cropped():
    import pymorgan as pm

    rng = np.random.default_rng(11)
    t = np.concatenate([np.linspace(-20.0, -0.5, 45), np.geomspace(0.05, 40.0, 75)])
    ch = np.linspace(500.0, 600.0, 14)
    D_clean = np.outer(np.exp(-np.clip(t, 0.0, None) / 3.0) * (t > 0), np.sin(np.linspace(0, 3, 14)))
    sigma_true = 2.5e-2
    Dn = D_clean + rng.normal(0.0, sigma_true, D_clean.shape)
    ds = pm.Dataset1D(Dn[:, :, None], t, ch, {"unitsT_ltx": "ps", "unitsL_ltx": "nm"})

    res = _solve(
        ds,
        n_taus=41,
        tau_range=(0.1, 40.0),
        delay_range=(0.2, 40.0),
        regulariser="maxent",
        alpha_method="chi2",
    )
    assert res.t.min() >= 0.2
    assert res.sigma == pytest.approx(sigma_true, rel=0.25)
