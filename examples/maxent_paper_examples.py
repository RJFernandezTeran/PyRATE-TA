"""Reproduce synthetic-data examples from the MaxEnt LDA literature.

Covers:
  - lk06      : Lorenz-Fonfria & Kandori, Appl. Spectrosc. 60, 407 (2006)
  - lk07a     : Lorenz-Fonfria & Kandori, Appl. Spectrosc. 61, 74 (2007)
  - lk07b     : Lorenz-Fonfria & Kandori, Appl. Spectrosc. 61, 428 (2007)
  - bryan     : Bryan, Eur. Biophys. J. 18, 165 (1990) Fig. 1 / Table 1
  - langowski : Langowski & Bryan, Macromolecules 24, 6346 (1991) Fig. 2 (g1 analogue)

Run from the repository root with::

    python examples/maxent_paper_examples.py [--out ./maxent_paper_out] [--cases all] [--seed 0]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ALL_CASES = ("lk06", "lk07a", "lk07b", "bryan", "langowski")


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #
def selectors(prob) -> dict:
    """Scan alpha and collect ``log10(lambda) = log10(2*alpha)`` for four selectors."""
    from pyrate_ta.fit import maxent as me

    scan = me.scan_alpha(prob)
    alphas: dict[str, float] = {}
    log_lam: dict[str, float] = {}
    for method in ("bayes", "lcurve", "gcv", "chi2"):
        a = float(me.select_alpha(scan, method, n_data=prob.n_data))
        alphas[method] = a
        log_lam[method] = float(np.log10(2.0 * a))
    sol = me.solve(prob, alphas["bayes"])
    return {"scan": scan, "alphas": alphas, "log_lam": log_lam, "sol": sol}


def noise_free_solve(prob, *, maxiter: int = 500, decades: float = 14.0):
    """Decrease alpha until weighted residual <= 1e-6 or solver stops converging.

    Callers should construct ``prob`` with ``weights = 1 / sigma_ref`` where
    ``sigma_ref = 1e-6 * max|D|`` so the weighted system is well scaled.
    """
    from pyrate_ta.fit import maxent as me

    dw_norm = float(np.linalg.norm(prob.dw))
    a_start = 100.0 * float(prob.sig[0] ** 2) * 2.0 * float(prob.m.max())
    a_floor = a_start * 10.0 ** (-decades)
    a = a_start
    hh = None
    last_conv = None
    sol = None
    retried = False
    while a >= a_floor:
        cur_maxiter = maxiter
        sol = me.solve(prob, a, h0=hh, maxiter=cur_maxiter)
        if not bool(sol.converged.all()) and not retried:
            retried = True
            sol = me.solve(prob, a, h0=hh, maxiter=2000)
        if bool(sol.converged.all()):
            last_conv = sol
            hh = sol.h
            rel = float(np.linalg.norm(prob.dw - prob.Tw @ sol.h)) / dw_norm
            if rel <= 1e-6:
                return sol, rel, True, float(sol.t.max()), int((~sol.converged).sum())
        else:
            break
        a *= 10.0**-0.25
    used = last_conv if last_conv is not None else sol
    assert used is not None
    rel = float(np.linalg.norm(prob.dw - prob.Tw @ used.h)) / dw_norm
    return used, rel, bool(used.converged.all()), float(used.t.max()), int((~used.converged).sum())


def noise_free_ladder(
    A: np.ndarray,
    D: np.ndarray,
    prior: np.ndarray,
    *,
    maxiter: int = 500,
    decades: float = 14.0,
):
    """Try weight scales ``sigma_ref = factor * max|D|`` for factors ``(1, 1e-3, 1e-6)``."""
    from pyrate_ta.fit import maxent as me

    d_max = float(np.abs(D).max()) or 1.0
    best = None
    for factor, label in ((1.0, "1"), (1e-3, "1e-3"), (1e-6, "1e-6")):
        sigma_ref = factor * d_max
        w = np.full(A.shape[0], 1.0 / sigma_ref)
        prob = me.prepare_problem(A, D, prior, weights=w)
        sol, rel, conv, tmax, unconv = noise_free_solve(prob, maxiter=maxiter, decades=decades)
        cand = (sol, rel, conv, tmax, unconv, label)
        if rel <= 1e-6:
            return cand
        if best is None or rel < best[1]:
            best = cand
    assert best is not None
    return best


def peaks(
    logtau: np.ndarray, profile: np.ndarray, min_frac: float = 0.05
) -> list[tuple[float, float, float]]:
    """Find parabolic peak centroids, heights, and interpolated FWHH on a uniform ``logtau`` grid."""
    y = np.asarray(profile, dtype=float)
    x = np.asarray(logtau, dtype=float)
    if y.size < 3 or y.max() <= 0:
        return []
    thresh = min_frac * float(y.max())
    dx = float(x[1] - x[0])
    idx = np.where((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] > thresh))[0] + 1
    out: list[tuple[float, float, float]] = []
    for i in idx:
        p0, p1, p2 = float(y[i - 1]), float(y[i]), float(y[i + 1])
        denom = p0 - 2.0 * p1 + p2
        shift = 0.5 * (p0 - p2) / denom if denom < 0 else 0.0
        shift = float(np.clip(shift, -0.5, 0.5))
        pos = float(x[i] + shift * dx)
        height = float(p1 - 0.25 * (p0 - p2) * shift)
        half = 0.5 * height

        x_left = float("nan")
        for j in range(i - 1, -1, -1):
            if y[j] <= half:
                denom_l = float(y[j + 1] - y[j])
                frac = (half - y[j]) / denom_l if denom_l != 0 else 0.0
                x_left = float(x[j] + frac * (x[j + 1] - x[j]))
                break

        x_right = float("nan")
        for j in range(i + 1, y.size):
            if y[j] <= half:
                denom_r = float(y[j - 1] - y[j])
                frac = (half - y[j]) / denom_r if denom_r != 0 else 0.0
                x_right = float(x[j] - frac * (x[j] - x[j - 1]))
                break

        fwhh = (
            float(x_right - x_left)
            if np.isfinite(x_left) and np.isfinite(x_right)
            else float("nan")
        )
        out.append((pos, height, fwhh))
    return out


def match_true(
    pks: list[tuple[float, float, float]],
    true_logt: np.ndarray | list[float],
    tol: float = 0.25,
) -> tuple[list[tuple[float, float, float] | None], int]:
    """Match detected peaks 1-to-1 against ``true_logt`` within ``tol``; return extras count."""
    used: set[int] = set()
    matched: list[tuple[float, float, float] | None] = []
    for t0 in true_logt:
        best_i = -1
        best_dist = float("inf")
        for i, (pos, _h, _w) in enumerate(pks):
            if i in used:
                continue
            d = abs(pos - float(t0))
            if d <= tol and d < best_dist:
                best_dist = d
                best_i = i
        if best_i >= 0:
            used.add(best_i)
            matched.append(pks[best_i])
        else:
            matched.append(None)
    extra = len(pks) - len(used)
    return matched, extra


def _fmt_matched(
    pks: list[tuple[float, float, float]], true_logt: np.ndarray | list[float], tol: float = 0.25
) -> tuple[str, str, int]:
    matched, extra = match_true(pks, true_logt, tol=tol)
    pos_s = ", ".join(f"{m[0]:.3f}" if m is not None else "missed" for m in matched)
    fwhh_s = ", ".join(
        f"{m[2]:.3f}"
        if (m is not None and np.isfinite(m[2]))
        else ("missed" if m is None else "nan")
        for m in matched
    )
    return pos_s, fwhh_s, extra


def artefact_ratio(
    logtau: np.ndarray,
    profile: np.ndarray,
    true_logtaus: np.ndarray | list[float],
    tol: float = 0.2,
) -> float:
    """Smallest true-peak height divided by largest local maximum > ``tol`` away from all true taus."""
    y = np.asarray(profile, dtype=float)
    x = np.asarray(logtau, dtype=float)
    trues = np.asarray(true_logtaus, dtype=float)
    idx = np.where((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] > 0))[0] + 1
    if idx.size == 0:
        return float("nan")
    art_heights: list[float] = []
    near_true: dict[int, float] = {}
    for i in idx:
        d = np.abs(trues - x[i])
        k = int(np.argmin(d))
        if d[k] <= tol:
            near_true[k] = max(near_true.get(k, 0.0), float(y[i]))
        else:
            art_heights.append(float(y[i]))
    if len(near_true) < trues.size:
        true_min = min(float(y[int(np.argmin(np.abs(x - t0)))]) for t0 in trues)
    else:
        true_min = min(near_true.values())
    if not art_heights:
        return float("inf")
    return float(true_min / max(art_heights))


def _format_table(title: str, rows: list[tuple[str, str, str, str]]) -> str:
    w0 = max(len("quantity"), *(len(r[0]) for r in rows))
    w1 = max(len("paper"), *(len(r[1]) for r in rows))
    w2 = max(len("ours"), *(len(r[2]) for r in rows))
    header = f"{'quantity':<{w0}} | {'paper':<{w1}} | {'ours':<{w2}} | note"
    sep = f"{'-' * w0}-+-{'-' * w1}-+-{'-' * w2}-+-----"
    lines = [f"=== {title} ===", header, sep]
    for q, p, o, n in rows:
        lines.append(f"{q:<{w0}} | {p:<{w1}} | {o:<{w2}} | {n}")
    return "\n".join(lines)


def _gaussian_band(x: np.ndarray, center: float, fwhh: float) -> np.ndarray:
    return np.exp(-4.0 * np.log(2.0) * ((x - center) / fwhh) ** 2)


# --------------------------------------------------------------------------- #
# Case 1: LK06 (Lorenz-Fonfria & Kandori 2006)                                #
# --------------------------------------------------------------------------- #
def run_lk06(out_dir: Path, seed: int) -> str:
    import matplotlib.pyplot as plt

    from pyrate_ta.fit import maxent as me
    from pyrate_ta.fit.lda import solve_lda

    t0_wall = time.perf_counter()
    ch = np.arange(1.0, 101.0)
    t = np.geomspace(0.004, 25.0, 39)

    def G(c: float) -> np.ndarray:
        return _gaussian_band(ch, c, 20.0) / (20.0 * 1.0645)

    # Note: paper text misprints appearing band as 35 CU; caption/Fig. 1B confirm 65 CU.
    das_fast_true = G(35.0) - G(65.0)
    das_slow_true = G(35.0) + G(65.0)
    D = np.outer(np.exp(-t / 1.0), das_fast_true) + np.outer(np.exp(-t / 5.62), das_slow_true)
    true_logt = np.array([0.0, 0.75])

    logtau = np.linspace(-1.5, 2.0, 71)  # 20 pts/decade
    A = np.exp(-t[:, None] / (10.0 ** logtau[None, :]))
    logtau_dense = np.linspace(-1.5, 2.0, 176)  # 50 pts/decade (2.5x denser for NEF 5)
    A_dense = np.exp(-t[:, None] / (10.0 ** logtau_dense[None, :]))

    # B: noise-free, NEF 0
    sol_b, rel_b, conv_b, tmax_b, unconv_b, fac_b = noise_free_ladder(
        A, D, me.default_prior(D, nef=0.0)
    )

    # C: noise-free, NEF 5, dense grid (full maxiter=500, decades=14.0)
    sol_c, rel_c, conv_c, tmax_c, unconv_c, fac_c = noise_free_ladder(
        A_dense, D, me.default_prior(D, nef=5.0)
    )

    # D: noisy, SNR 300 relative to t=0 peak, NEF 4
    sigma = float((2.0 * G(35.0)).max()) / 300.0
    rng = np.random.default_rng(seed)
    D_noisy = D + rng.normal(0.0, sigma, D.shape)
    w_d = np.full(t.size, 1.0 / sigma)
    prob_d = me.prepare_problem(A, D_noisy, me.default_prior(D_noisy, nef=4.0), weights=w_d)
    sel_d = selectors(prob_d)
    sol_d = sel_d["sol"]

    # E: channel-smoothed noisy data (FWHM 10 CU Gaussian), effective white sigma note
    kx = np.arange(-20, 21, dtype=float)
    g = np.exp(-4.0 * np.log(2.0) * (kx / 10.0) ** 2)
    g /= g.sum()
    D_smooth = np.vstack([np.convolve(row, g, mode="same") for row in D_noisy])
    sigma_eff = sigma * float(np.sqrt(np.sum(g * g)))
    w_e = np.full(t.size, 1.0 / sigma_eff)
    prob_e = me.prepare_problem(A, D_smooth, me.default_prior(D_smooth, nef=4.0), weights=w_e)
    sel_e = selectors(prob_e)
    sol_e = sel_e["sol"]

    # Package path check via solve_lda (D)
    res_pkg = solve_lda(
        D_noisy,
        t,
        tau_range=(10.0**-1.5, 100.0),
        points_per_decade=20,
        regulariser="maxent",
        nef=4.0,
        sigma=sigma,
        maxent_prior="per_probe",  # same prior as the direct run above
        delay_range=(0.0, 30.0),
    )

    def _halves(h: np.ndarray):
        return np.sum(np.abs(h[:, :50]), axis=1), np.sum(np.abs(h[:, 50:]), axis=1)

    b_lo, b_hi = _halves(sol_b.h)
    c_lo, c_hi = _halves(sol_c.h)

    prof_b = np.sum(np.abs(sol_b.h), axis=1)
    prof_c = np.sum(np.abs(sol_c.h), axis=1)
    prof_d = np.sum(np.abs(sol_d.h), axis=1)
    prof_e = np.sum(np.abs(sol_e.h), axis=1)
    prof_pkg = np.sum(np.abs(res_pkg.S_map), axis=0)
    logtau_pkg = np.log10(res_pkg.tau_grid)

    b_lo_pos, b_lo_w, b_lo_ex = _fmt_matched(peaks(logtau, b_lo), true_logt)
    b_hi_pos, b_hi_w, b_hi_ex = _fmt_matched(peaks(logtau, b_hi), true_logt)
    c_lo_pos, c_lo_w, c_lo_ex = _fmt_matched(peaks(logtau_dense, c_lo), true_logt)
    c_hi_pos, c_hi_w, c_hi_ex = _fmt_matched(peaks(logtau_dense, c_hi), true_logt)
    b_pos, _, b_ex = _fmt_matched(peaks(logtau, prof_b), true_logt)
    c_pos, _, c_ex = _fmt_matched(peaks(logtau_dense, prof_c), true_logt)
    d_pos, d_w, d_ex = _fmt_matched(peaks(logtau, prof_d), true_logt)
    e_pos, e_w, e_ex = _fmt_matched(peaks(logtau, prof_e), true_logt)
    pkg_pos, _, pkg_ex = _fmt_matched(peaks(logtau_pkg, prof_pkg), true_logt)

    ar_b = min(artefact_ratio(logtau, b_lo, true_logt), artefact_ratio(logtau, b_hi, true_logt))
    ar_c = min(
        artefact_ratio(logtau_dense, c_lo, true_logt),
        artefact_ratio(logtau_dense, c_hi, true_logt),
    )

    m_fast = (logtau >= -0.45) & (logtau <= 0.375)
    m_slow = (logtau >= 0.375) & (logtau <= 1.2)
    das_fast_rec = sol_d.h[m_fast, :].sum(axis=0)
    das_slow_rec = sol_d.h[m_slow, :].sum(axis=0)
    err_fast = float(np.linalg.norm(das_fast_rec - das_fast_true) / np.linalg.norm(das_fast_true))
    err_slow = float(np.linalg.norm(das_slow_rec - das_slow_true) / np.linalg.norm(das_slow_true))

    # Plots
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), sharex=True, sharey=True)
    panels = [
        (
            axes[0, 0],
            logtau,
            sol_b.h,
            f"B: noise-free NEF=0 (log10 lam={np.log10(2 * sol_b.alpha):.2f})",
        ),
        (
            axes[0, 1],
            logtau_dense,
            sol_c.h,
            f"C: noise-free NEF=5 (log10 lam={np.log10(2 * sol_c.alpha):.2f})",
        ),
        (
            axes[1, 0],
            logtau,
            sol_d.h,
            f"D: noisy SNR=300 NEF=4 (Bayes log10 lam={sel_d['log_lam']['bayes']:.2f})",
        ),
        (
            axes[1, 1],
            logtau,
            sol_e.h,
            f"E: ch-smoothed NEF=4 (Bayes log10 lam={sel_e['log_lam']['bayes']:.2f})",
        ),
    ]
    for ax, lt, h_mat, title in panels:
        vmax = float(np.max(np.abs(h_mat))) or 1.0
        ax.contourf(lt, ch, h_mat.T, levels=np.linspace(-vmax, vmax, 25), cmap="RdBu_r")
        ax.axvline(0.0, color="k", ls=":", lw=0.8)
        ax.axvline(0.75, color="k", ls=":", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-1.0, 1.5)
    axes[1, 0].set_xlabel(r"$\log_{10} \tau$")
    axes[1, 1].set_xlabel(r"$\log_{10} \tau$")
    axes[0, 0].set_ylabel("Channel")
    axes[1, 0].set_ylabel("Channel")
    fig.suptitle("LK06 2D MaxEnt maps (B, C, D, E; FSD 2F skipped)")
    fig.tight_layout()
    fig.savefig(out_dir / "lk06_maps.png", dpi=130)
    plt.close(fig)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax1.plot(logtau, b_lo / b_lo.max(), label="ch 1-50 (NEF 0)", color="0.5", ls="--")
    ax1.plot(logtau, b_hi / b_hi.max(), label="ch 51-100 (NEF 0)", color="0.2", ls=":")
    ax1.plot(logtau_dense, c_lo / c_lo.max(), label="ch 1-50 (NEF 5)", color="C0")
    ax1.plot(logtau_dense, c_hi / c_hi.max(), label="ch 51-100 (NEF 5)", color="C3")
    ax1.set_title("Fig. 3 analogue: half-channel profiles")
    ax1.set_xlabel(r"$\log_{10} \tau$")
    ax1.set_ylabel("Normalised amplitude")
    ax1.set_xlim(-1.0, 1.5)
    ax1.legend(fontsize=7)

    ax2.plot(logtau_dense, prof_c / prof_c.max(), label="C: noise-free NEF 5", color="k")
    ax2.plot(logtau, prof_b / prof_b.max(), label="B: noise-free NEF 0", color="0.55", ls="--")
    ax2.plot(logtau, prof_d / prof_d.max(), label="D: noisy NEF 4 (Bayes)", color="C0")
    ax2.set_title("Fig. 4 analogue: global Sum|F|")
    ax2.set_xlabel(r"$\log_{10} \tau$")
    ax2.set_xlim(-1.0, 1.5)
    ax2.legend(fontsize=7)

    ax3.plot(logtau, prof_d / prof_d.max(), label="D: unsmoothed (NEF 4)", color="0.5", ls="--")
    ax3.plot(logtau, prof_e / prof_e.max(), label="E: ch-smoothed (NEF 4)", color="C2")
    ax3.set_title("Fig. 5 analogue: smoothing")
    ax3.set_xlabel(r"$\log_{10} \tau$")
    ax3.set_xlim(-1.0, 1.5)
    ax3.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "lk06_profiles.png", dpi=130)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    ax1.plot(ch, das_fast_true, "k-", lw=1.8, label="True fast DAS")
    ax1.plot(ch, das_fast_rec, "C0--", lw=1.5, label=f"D recovered (rel L2={err_fast:.3f})")
    ax1.set_title(r"Fast component ($\log\tau \in [-0.45, 0.375]$)")
    ax1.set_xlabel("Channel")
    ax1.set_ylabel("Amplitude")
    ax1.legend(fontsize=8)
    ax2.plot(ch, das_slow_true, "k-", lw=1.8, label="True slow DAS")
    ax2.plot(ch, das_slow_rec, "C3--", lw=1.5, label=f"D recovered (rel L2={err_slow:.3f})")
    ax2.set_title(r"Slow component ($\log\tau \in [0.375, 1.2]$)")
    ax2.set_xlabel("Channel")
    ax2.legend(fontsize=8)
    fig.suptitle("LK06 Fig. 4B analogue: DAS comparison (noisy D)")
    fig.tight_layout()
    fig.savefig(out_dir / "lk06_das.png", dpi=130)
    plt.close(fig)

    dt = time.perf_counter() - t0_wall
    rows = [
        (
            "Runtime (s)",
            "10s (B), 2m (C), 15s (D/E)",
            f"{dt:.2f} (all)",
            "ASSUMED grid range [-1.5, 2.0]",
        ),
        (
            "B (NEF 0) noise-free conv",
            "rel res <= 1e-6",
            f"conv={conv_b}, rel={rel_b:.2e}",
            f"scale={fac_b}, t_max={tmax_b:.1e}, unconv={unconv_b}, log10(lam)={np.log10(2 * sol_b.alpha):.2f}",
        ),
        (
            "C (NEF 5) noise-free conv",
            "rel res <= 1e-6",
            f"conv={conv_c}, rel={rel_c:.2e}",
            f"scale={fac_c}, t_max={tmax_c:.1e}, unconv={unconv_c}, log10(lam)={np.log10(2 * sol_c.alpha):.2f}",
        ),
        (
            "Fig. 3 B FWHH (halves)",
            "0.10 - 0.15",
            f"{b_lo_w} / {b_hi_w}",
            f"ch 1-50 ({b_lo_pos}, extra={b_lo_ex}) / ch 51-100 ({b_hi_pos}, extra={b_hi_ex})",
        ),
        (
            "Fig. 3 C FWHH (halves)",
            "0.04 - 0.05",
            f"{c_lo_w} / {c_hi_w}",
            f"dense 50/dec; pos ({c_lo_pos})/({c_hi_pos}), extra={c_lo_ex}/{c_hi_ex}",
        ),
        ("Fig. 3 artefact ratio B / C", "< 10 / > 50", f"{ar_b:.1f} / {ar_c:.1f}", "tol=0.2 dec"),
        (
            "Fig. 4 noise-free peaks B / C",
            "0, 0.75",
            f"B: {b_pos} / C: {c_pos}",
            f"extra peaks: B={b_ex}, C={c_ex}",
        ),
        (
            "Fig. 4 D peaks (noisy)",
            "-0.016, 0.762",
            d_pos,
            f"extra peaks: {d_ex}; Bayes log10(lam)={sel_d['log_lam']['bayes']:.2f}",
        ),
        ("Fig. 4 D FWHH", "~0.18", d_w, "SNR=300"),
        (
            "Fig. 5 E peaks (smoothed)",
            "-0.004, 0.754",
            e_pos,
            f"extra peaks: {e_ex}; Bayes assumes white noise",
        ),
        ("Fig. 5 E FWHH", "0.15", e_w, f"eff sigma={sigma_eff:.2e}"),
        (
            "D DAS rel L2 error",
            "nearly identical",
            f"fast={err_fast:.3f}, slow={err_slow:.3f}",
            "sum over [-0.45,0.375], [0.375,1.2]",
        ),
        (
            "D selectors (log10 lam)",
            "chi2/N~1 (NS)",
            ", ".join(f"{k}={v:.2f}" for k, v in sel_d["log_lam"].items()),
            "Bayes/L-curve/GCV/chi2",
        ),
        (
            "solve_lda package peaks (D)",
            "-0.016, 0.762",
            pkg_pos,
            f"extra peaks: {pkg_ex}; tau_range=(10^-1.5, 100), ppd=20",
        ),
    ]
    return _format_table("Case LK06 (Lorenz-Fonfria & Kandori 2006)", rows)


# --------------------------------------------------------------------------- #
# Shared helper for LK07a / LK07b ADC + pseudo-log binning                    #
# --------------------------------------------------------------------------- #
def _adc_kernel(t: np.ndarray, taus: np.ndarray, dt: float = 5.0) -> np.ndarray:
    u = dt / (2.0 * taus[None, :])
    adc = np.where(u < 1e-6, 1.0 + u * u / 6.0, np.sinh(u) / u)
    return np.exp(-t[:, None] / taus[None, :]) * adc


def _pseudo_log_bin(t_raw: np.ndarray, *arrays: np.ndarray, sigma_raw: float):
    edges = 10.0 ** np.arange(np.log10(2.5), np.log10(31277.5) + 0.05, 0.05)
    bins = np.clip(np.digitize(t_raw, edges, right=False) - 1, 0, len(edges) - 2)
    t_out, counts = [], []
    arrs_out = [[] for _ in arrays]
    for b in range(len(edges) - 1):
        m = bins == b
        n = int(np.sum(m))
        if n == 0:
            continue
        t_out.append(float(t_raw[m].mean()))
        counts.append(n)
        for idx, arr in enumerate(arrays):
            arrs_out[idx].append(arr[m].mean(axis=0))
    t_bin = np.array(t_out)
    sigma_bin = sigma_raw / np.sqrt(np.array(counts, dtype=float))
    return t_bin, sigma_bin, [np.asarray(a) for a in arrs_out]


# --------------------------------------------------------------------------- #
# Case 2: LK07a (single trace, partially specified)                           #
# --------------------------------------------------------------------------- #
def _run_lk07a_once(
    t_raw: np.ndarray,
    D_raw: np.ndarray,
    A_inv_raw: np.ndarray,
    sigma_raw: float,
    seed: int,
    nefs: tuple[float, ...] = (4.0, 2.0, 0.0),
):
    from pyrate_ta.fit import maxent as me

    rng = np.random.default_rng(seed)
    D_noisy_raw = D_raw + rng.normal(0.0, sigma_raw, D_raw.shape)
    t_bin, sigma_bin, (D_bin, A_bin) = _pseudo_log_bin(
        t_raw, D_noisy_raw, A_inv_raw, sigma_raw=sigma_raw
    )
    weights = 1.0 / sigma_bin

    sels = []
    for k, nef in enumerate(nefs):
        dk = D_bin[:, k : k + 1]
        prob = me.prepare_problem(A_bin, dk, me.default_prior(dk, nef=nef), weights=weights)
        sels.append(selectors(prob))
    return t_bin, sels


def run_lk07a(out_dir: Path, seed: int) -> str:
    import matplotlib.pyplot as plt

    t0_wall = time.perf_counter()
    t_raw = 2.5 + 5.0 * np.arange(6256, dtype=float)
    centres = np.array([0.135, 1.52, 2.193, 2.685, 3.201, 3.628])
    amps = np.array([2.0, -1.0, 1.5, 0.1, -1.2, 0.8]) * 1e-4  # ASSUMED

    fine_logt = np.arange(-0.5, 4.5 + 1e-9, 0.002)
    A_fine_raw = _adc_kernel(t_raw, 10.0**fine_logt)

    f_narrow = np.zeros_like(fine_logt)
    for c, a in zip(centres, amps, strict=True):
        f_narrow[int(np.argmin(np.abs(fine_logt - c)))] += a

    def _cont_dist(fwhm: float) -> np.ndarray:
        f = np.zeros_like(fine_logt)
        for c, a in zip(centres, amps, strict=True):
            g = _gaussian_band(fine_logt, c, fwhm)
            f += a * (g / g.sum())
        return f

    f_inter = _cont_dist(0.2)
    f_broad = _cont_dist(0.5)
    logtau = np.linspace(-0.5, 4.5, 101)
    A_inv_raw = _adc_kernel(t_raw, 10.0**logtau)
    D_raw = np.column_stack([A_fine_raw @ f_narrow, A_fine_raw @ f_inter, A_fine_raw @ f_broad])

    t_bin, sels_pri = _run_lk07a_once(t_raw, D_raw, A_inv_raw, sigma_raw=5e-6, seed=seed)
    _, sels_sen = _run_lk07a_once(t_raw, D_raw, A_inv_raw, sigma_raw=5e-5, seed=seed)

    # 5-seed selector check on narrow trace at sigma_raw = 5e-6
    seed_logs = {m: [] for m in ("bayes", "lcurve", "gcv", "chi2")}
    order_hits = 0
    for s_off in range(5):
        _, ss = _run_lk07a_once(
            t_raw, D_raw[:, 0:1], A_inv_raw, sigma_raw=5e-6, seed=seed + s_off, nefs=(4.0,)
        )
        ll_m = ss[0]["log_lam"]
        for m in seed_logs:
            seed_logs[m].append(ll_m[m])
        if ll_m["bayes"] < ll_m["lcurve"] <= ll_m["gcv"] + 1e-9 and ll_m["gcv"] < ll_m["chi2"]:
            order_hits += 1

    def _mean_sd(vals: list[float]) -> str:
        arr = np.asarray(vals, dtype=float)
        return f"{arr.mean():.2f} +- {arr.std(ddof=1):.2f}"

    # Plot primary (sigma_raw = 5e-6)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    scale = 1e4
    labels = ("narrow (delta)", "intermediate (FWHM 0.2)", "broad (FWHM 0.5)")
    nefs = (4, 2, 0)
    for ax, sel_d, f_true, lbl, nef in zip(
        (axes[0, 0], axes[0, 1], axes[1, 0]),
        sels_pri,
        (f_narrow, f_inter, f_broad),
        labels,
        nefs,
        strict=True,
    ):
        s = sel_d["sol"]
        lam_b = sel_d["log_lam"]["bayes"]
        ax.plot(logtau, s.h[:, 0] * scale, "C0-", label=f"Bayes (NEF={nef})")
        if f_true is f_narrow:
            for c, a in zip(centres, amps, strict=True):
                ax.vlines(c, 0.0, a * scale, colors="0.4", linestyles=":", lw=1.2)
        else:
            step_ratio = (logtau[1] - logtau[0]) / (fine_logt[1] - fine_logt[0])
            ax.plot(fine_logt, f_true * step_ratio * scale, "0.4", ls="--", label="True (rescaled)")
        ax.axhline(0.0, color="k", lw=0.6)
        ax.set_title(f"{lbl} (Bayes log10 lam={lam_b:.2f})", fontsize=9)
        ax.set_xlabel(r"$\log_{10}(\tau/\mu\mathrm{s})$")
        ax.set_ylabel(r"Amplitude ($10^{-4}$ AU)")
        ax.legend(fontsize=7)

    sel0 = sels_pri[0]
    scan = sel0["scan"]
    ll = np.log10(2.0 * scan.alphas)
    ax_ev = axes[1, 1]
    ax_ev.plot(ll, scan.log_post - scan.log_post.max(), "k-", label="Bayes log p")
    for m_name, col in (("bayes", "C0"), ("lcurve", "C1"), ("gcv", "C2"), ("chi2", "C3")):
        ax_ev.axvline(
            sel0["log_lam"][m_name],
            color=col,
            ls="--",
            label=f"{m_name}={sel0['log_lam'][m_name]:.2f}",
        )
    ax_ev.set_ylim(-25, 2)
    ax_ev.set_xlabel(r"$\log_{10}\lambda$")
    ax_ev.set_ylabel(r"$\Delta\log p$")
    ax_ev.set_title(r"Narrow trace ($\sigma=5\times10^{-6}$): Fig. 7 selectors", fontsize=9)
    ax_ev.legend(fontsize=7)
    fig.suptitle("LK07a 1D synthetic reproduction (Bayes strength; ASSUMED amps & sigma)")
    fig.tight_layout()
    fig.savefig(out_dir / "lk07a.png", dpi=130)
    plt.close(fig)

    rows = [
        ("Pseudo-log binned points", "65", f"{len(t_bin)}", "edges step 0.05 dec"),
    ]
    for idx, (lbl, nef) in enumerate(zip(labels, nefs, strict=True)):
        pos_p, w_p, ex_p = _fmt_matched(
            peaks(logtau, np.abs(sels_pri[idx]["sol"].h[:, 0])), centres
        )
        pos_s, _, ex_s = _fmt_matched(peaks(logtau, np.abs(sels_sen[idx]["sol"].h[:, 0])), centres)
        rows.append(
            (
                f"{lbl} NEF={nef} (sig=5e-6)",
                "0.135, 1.52, 2.193, (2.685), 3.201, 3.628",
                pos_p,
                f"FWHH={w_p}; extra={ex_p}; log10(lam)={sels_pri[idx]['log_lam']['bayes']:.2f}",
            )
        )
        rows.append(
            (
                f"{lbl} NEF={nef} (sig=5e-5)",
                "0.135, 1.52, 2.193, (2.685), 3.201, 3.628",
                pos_s,
                f"sensitivity; extra={ex_s}; log10(lam)={sels_sen[idx]['log_lam']['bayes']:.2f}",
            )
        )
    rows.extend(
        [
            (
                "Fig. 7 Bayes (sig=5e-6, 5 seeds)",
                "~2.65 (order #1)",
                _mean_sd(seed_logs["bayes"]),
                "absolute lam is unit-dependent (S~data); compare ordering/spacing only",
            ),
            (
                "Fig. 7 L-curve (sig=5e-6, 5 seeds)",
                "3.01 (order #2)",
                _mean_sd(seed_logs["lcurve"]),
                f"seed 0={sels_pri[0]['log_lam']['lcurve']:.2f}; sig=5e-5={sels_sen[0]['log_lam']['lcurve']:.2f}",
            ),
            (
                "Fig. 7 GCV (sig=5e-6, 5 seeds)",
                "3.08 (order #3)",
                _mean_sd(seed_logs["gcv"]),
                f"seed 0={sels_pri[0]['log_lam']['gcv']:.2f}; sig=5e-5={sels_sen[0]['log_lam']['gcv']:.2f}",
            ),
            (
                "Fig. 7 chi2 (sig=5e-6, 5 seeds)",
                "4.48 (order #4)",
                _mean_sd(seed_logs["chi2"]),
                f"sig=5e-5: bayes={sels_sen[0]['log_lam']['bayes']:.2f}, chi2={sels_sen[0]['log_lam']['chi2']:.2f}",
            ),
            (
                "Ordering Bayes<L-curve<=GCV<chi2",
                "holds",
                f"{order_hits}/5 seeds (sig=5e-6)",
                "N=66 trace: sqrt(2N)~11 fluctuates chi2",
            ),
        ]
    )
    dt = time.perf_counter() - t0_wall
    return (
        _format_table("Case LK07a (Appl. Spectrosc. 61, 74, 2007; 1D)", rows)
        + f"\nRuntime: {dt:.2f} s"
    )


# --------------------------------------------------------------------------- #
# Case 3: LK07b (2D global MaxEnt, partially specified)                       #
# --------------------------------------------------------------------------- #
def run_lk07b(out_dir: Path, seed: int) -> str:
    import matplotlib.pyplot as plt

    from pyrate_ta.fit import maxent as me

    t0_wall = time.perf_counter()
    t_raw = 2.5 + 5.0 * np.arange(6256, dtype=float)
    true_logt = np.array([0.135, 1.520, 2.193, 2.685, 3.201, 3.628])
    ch = np.arange(1800.0, 949.0, -8.0)  # 107 channels

    rng_spec = np.random.default_rng(1)
    das_true = np.zeros((true_logt.size, ch.size))
    for i in range(true_logt.size):
        for _ in range(3):
            centre = float(rng_spec.uniform(970.0, 1780.0))
            amp = float(rng_spec.normal(0.0, 1e-4))
            das_true[i] += amp * _gaussian_band(ch, centre, 16.0)

    A_comp_raw = _adc_kernel(t_raw, 10.0**true_logt)
    D_raw = A_comp_raw @ das_true
    logtau = np.linspace(-0.5, 4.5, 101)
    A_inv_raw = _adc_kernel(t_raw, 10.0**logtau)

    # Ideal (noise-free) via scaling ladder
    t_bin, sigma_bin_pri, (D_bin, A_bin) = _pseudo_log_bin(t_raw, D_raw, A_inv_raw, sigma_raw=5e-6)
    sol_id, rel_id, conv_id, tmax_id, unconv_id, fac_id = noise_free_ladder(
        A_bin, D_bin, me.default_prior(D_bin, nef=4.0)
    )

    def _run_noisy(sig_raw: float):
        rng = np.random.default_rng(seed)
        Dn_raw = D_raw + rng.normal(0.0, sig_raw, D_raw.shape)
        _, sig_bin, (Dn_bin,) = _pseudo_log_bin(t_raw, Dn_raw, sigma_raw=sig_raw)
        prob_no = me.prepare_problem(
            A_bin, Dn_bin, me.default_prior(Dn_bin, nef=4.0), weights=1.0 / sig_bin
        )
        return selectors(prob_no)

    sel_pri = _run_noisy(5e-6)
    sel_sen = _run_noisy(5e-5)

    prof_id = np.sum(np.abs(sol_id.h), axis=1)
    prof_pri = np.sum(np.abs(sel_pri["sol"].h), axis=1)
    prof_sen = np.sum(np.abs(sel_sen["sol"].h), axis=1)

    id_pos, id_w, id_ex = _fmt_matched(peaks(logtau, prof_id), true_logt)
    pri_pos, pri_w, pri_ex = _fmt_matched(peaks(logtau, prof_pri), true_logt)
    sen_pos, sen_w, sen_ex = _fmt_matched(peaks(logtau, prof_sen), true_logt)

    # Plot primary sigma_raw = 5e-6 + sensitivity dashed in profile panel
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(logtau, prof_id / prof_id.max(), "0.4", ls="--", label="Ideal (noise-free)")
    ax1.plot(
        logtau,
        prof_pri / prof_pri.max(),
        "C0-",
        label=f"Noisy sig=5e-6 (log lam={sel_pri['log_lam']['bayes']:.2f})",
    )
    ax1.plot(
        logtau,
        prof_sen / prof_sen.max(),
        "C1--",
        lw=1.2,
        label=f"Noisy sig=5e-5 (log lam={sel_sen['log_lam']['bayes']:.2f})",
    )
    for lt0 in true_logt:
        ax1.axvline(lt0, color="C3", ls=":", lw=0.8)
    ax1.set_title("LK07b Fig. 3/4 analogue: cumulative Sum|F|", fontsize=10)
    ax1.set_xlabel(r"$\log_{10}(\tau/\mu\mathrm{s})$")
    ax1.set_ylabel("Normalised amplitude")
    ax1.legend(fontsize=7)

    vmax = float(np.max(np.abs(sel_pri["sol"].h))) or 1.0
    ax2.contourf(logtau, ch, sel_pri["sol"].h.T, levels=np.linspace(-vmax, vmax, 25), cmap="RdBu_r")
    ax2.invert_yaxis()
    ax2.set_title(r"LK07b Fig. 4A analogue: Bayes map ($\sigma=5\times10^{-6}$)", fontsize=10)
    ax2.set_xlabel(r"$\log_{10}(\tau/\mu\mathrm{s})$")
    ax2.set_ylabel(r"Wavenumber ($\mathrm{cm}^{-1}$)")
    fig.suptitle("LK07b 2D reproduction (ASSUMED synthetic DAS & white sigma)")
    fig.tight_layout()
    fig.savefig(out_dir / "lk07b.png", dpi=130)
    plt.close(fig)

    def _order_ok(ll: dict[str, float]) -> str:
        vals = [(k, ll[k]) for k in ("bayes", "gcv", "lcurve", "chi2")]
        s = ", ".join(f"{k}={v:.2f}" for k, v in vals)
        ok = ll["bayes"] < ll["chi2"] and min(ll["gcv"], ll["lcurve"]) < ll["chi2"]
        return f"{s} (Bayes<chi2={ok})"

    dt = time.perf_counter() - t0_wall
    rows = [
        (
            "Ideal peaks (NEF 4)",
            "0.135, 1.519, 2.193, 2.684, 3.200, 3.629",
            id_pos,
            f"extra={id_ex}; scale={fac_id}, conv={conv_id}, rel={rel_id:.2e}, t_max={tmax_id:.1e}, unconv={unconv_id}",
        ),
        ("Ideal FWHH", "~0.04", id_w, f"ASSUMED DAS; sigma_ref factor={fac_id}"),
        (
            "Realistic peaks (sig=5e-6)",
            "0.23, 1.50, 2.18, 2.70, 3.19, 3.64",
            pri_pos,
            f"extra={pri_ex}; FWHH={pri_w}; white sigma (paper correlated)",
        ),
        (
            "Realistic peaks (sig=5e-5)",
            "0.23, 1.50, 2.18, 2.70, 3.19, 3.64",
            sen_pos,
            f"sensitivity; extra={sen_ex}; FWHH={sen_w}",
        ),
        (
            "Selectors sig=5e-6 (log10 lam)",
            "bayes=2.43 < gcv=2.70 < lcurve=2.91 < chi2=4.25",
            _order_ok(sel_pri["log_lam"]),
            "unit-dep absolute lam; +/-0.3 Eq.11 conv",
        ),
        (
            "Selectors sig=5e-5 (log10 lam)",
            "bayes=2.43 < gcv=2.70 < lcurve=2.91 < chi2=4.25",
            _order_ok(sel_sen["log_lam"]),
            "sensitivity at 10x larger noise",
        ),
    ]
    return (
        _format_table("Case LK07b (Appl. Spectrosc. 61, 428, 2007; 2D)", rows)
        + f"\nRuntime: {dt:.2f} s"
    )


# --------------------------------------------------------------------------- #
# Case 4: Bryan 1990 Fig. 1 / Table 1 (cosine kernel)                         #
# --------------------------------------------------------------------------- #
def _bryan_kernel(j_vals: np.ndarray, k_vals: np.ndarray) -> np.ndarray:
    return np.cos(np.pi * np.outer(j_vals, k_vals) / 500.0)


def run_bryan(out_dir: Path, seed: int) -> str:
    import matplotlib.pyplot as plt

    from pyrate_ta.fit import maxent as me

    t0_wall = time.perf_counter()
    target_sv = np.array(
        [17.37, 16.48, 15.81, 15.81, 15.81, 15.81, 15.81, 15.81, 15.78, 14.71, 7.65, 1.56]
    )
    variants = [
        ("j=1..50, k=1..100", np.arange(1, 51, dtype=float), np.arange(1, 101, dtype=float)),
        ("j=0..49, k=1..100", np.arange(0, 50, dtype=float), np.arange(1, 101, dtype=float)),
        ("j=1..50, k=0..99", np.arange(1, 51, dtype=float), np.arange(0, 100, dtype=float)),
        ("j=0..49, k=0..99", np.arange(0, 50, dtype=float), np.arange(0, 100, dtype=float)),
    ]
    chosen_label, chosen_j, chosen_k, chosen_sv = None, None, None, None
    best_rel = float("inf")
    sv_report: list[str] = []
    for lbl, jv, kv in variants:
        sv = np.linalg.svd(_bryan_kernel(jv, kv), compute_uv=False)[:12]
        rel = float(np.max(np.abs(sv - target_sv) / target_sv))
        sv_report.append(f"{lbl}: max_rel={rel:.4f}")
        if rel <= 0.015 and chosen_label is None:
            chosen_label, chosen_j, chosen_k, chosen_sv, best_rel = lbl, jv, kv, sv, rel
    if chosen_label is None:
        chosen_label, chosen_j, chosen_k = variants[0]
        chosen_sv = np.linalg.svd(_bryan_kernel(chosen_j, chosen_k), compute_uv=False)[:12]
        best_rel = float(np.max(np.abs(chosen_sv - target_sv) / target_sv))

    T = _bryan_kernel(chosen_j, chosen_k)
    f_true = np.zeros(100)
    for k_pos, amp in ((10, 10.0), (20, 5.0), (60, 5.0)):
        f_true[int(np.argmin(np.abs(chosen_k - k_pos)))] = amp

    D_clean = (T @ f_true)[:, None]
    sigma = 0.02 * float(np.abs(D_clean).max())
    rng = np.random.default_rng(seed)
    D_noisy = D_clean + rng.normal(0.0, sigma, D_clean.shape)
    weights = np.full(T.shape[0], 1.0 / sigma)

    prob = me.prepare_problem(T, D_noisy, m=0.1, weights=weights)
    scan = me.scan_alpha(prob)
    a_bayes = float(me.select_alpha(scan, "bayes", n_data=prob.n_data))
    sol = me.solve(prob, a_bayes)
    C = me.covariance(prob, sol, 0)

    def _window_stats(mask: np.ndarray) -> tuple[float, float]:
        val = float(sol.h[mask, 0].sum())
        sub = C[np.ix_(mask, mask)]
        sd = float(np.sqrt(max(float(sub.sum()), 0.0)))
        return val, sd

    m1 = (chosen_k >= 5) & (chosen_k <= 15)
    m2 = (chosen_k >= 16) & (chosen_k <= 25)
    m3 = (chosen_k >= 55) & (chosen_k <= 65)
    m_bg = ~(m1 | m2 | m3)
    m12 = m1 | m2

    v1, s1 = _window_stats(m1)
    v2, s2 = _window_stats(m2)
    v3, s3 = _window_stats(m3)
    vbg, sbg = _window_stats(m_bg)
    v12, s12 = _window_stats(m12)
    ng = float(me.evidence(prob, sol)["n_good"].sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.plot(chosen_k, sol.h[:, 0], "C0-", label=f"MaxEnt S1 (alpha={a_bayes:.2f}, Ng={ng:.1f})")
    ax1.vlines(
        chosen_k[f_true > 0],
        0.0,
        f_true[f_true > 0],
        colors="k",
        linestyles=":",
        lw=1.4,
        label="True spikes",
    )
    ax1.axhline(0.0, color="0.5", lw=0.6)
    ax1.set_title(f"Reconstructed map ({chosen_label})", fontsize=9)
    ax1.set_xlabel("k")
    ax1.set_ylabel("Amplitude")
    ax1.legend(fontsize=8)

    log_a = np.log10(scan.alphas)
    ax2.plot(log_a, scan.log_post - scan.log_post.max(), "k-")
    ax2.axvline(
        np.log10(a_bayes), color="C0", ls="--", label=f"Bayes log10(alpha)={np.log10(a_bayes):.2f}"
    )
    ax2.set_ylim(-15, 1)
    ax2.set_title("Bayesian posterior for alpha", fontsize=9)
    ax2.set_xlabel(r"$\log_{10}\alpha$")
    ax2.set_ylabel(r"$\Delta\log p(\alpha|D)$")
    ax2.legend(fontsize=8)
    fig.suptitle("Bryan 1990 Fig. 1 / Table 1 (cosine kernel, signed S1 vs positive-only)")
    fig.tight_layout()
    fig.savefig(out_dir / "bryan.png", dpi=130)
    plt.close(fig)

    dt = time.perf_counter() - t0_wall
    rows = [
        (
            "First 12 singular values",
            "17.37, 16.48, 15.81x6...",
            f"max rel err {best_rel:.4f} ({chosen_label})",
            "; ".join(sv_report[:2]),
        ),
        (
            "Peak 1 [5..15]",
            "10.47 +- 1.51",
            f"{v1:.2f} +- {s1:.2f}",
            "ASSUMED pos k=10,20,60; S1 vs pos-only",
        ),
        (
            "Peak 2 [16..25]",
            "4.65 +- 1.49",
            f"{v2:.2f} +- {s2:.2f}",
            "ASSUMED m=0.1; large cov err",
        ),
        (
            "Peak 3 [55..65]",
            "5.03 +- 0.10",
            f"{v3:.2f} +- {s3:.2f}",
            "differs (1.5 vs 0.10): signed S1 & m=0.1",
        ),
        ("Background", "0.08 +- 0.55", f"{vbg:.2f} +- {sbg:.2f}", "outside peak windows"),
        (
            "Peaks 1+2 sum",
            "15.12 +- 0.52",
            f"{v12:.2f} +- {s12:.2f}",
            "sum error < individual (neg corr)",
        ),
    ]
    return (
        _format_table("Case Bryan 1990 (Eur. Biophys. J. 18, 165; cosine kernel)", rows)
        + f"\nRuntime: {dt:.2f} s"
    )


# --------------------------------------------------------------------------- #
# Case 5: Langowski 1991 (linear g1 analogue of Fig. 2)                       #
# --------------------------------------------------------------------------- #
def _langowski_metrics(logtau: np.ndarray, profile: np.ndarray, t1: float, t2: float):
    mask = (logtau >= -3.9) & (logtau <= -2.6)
    sub_x = logtau[mask]
    sub_y = np.asarray(profile, dtype=float)[mask]
    # Use peaks() inside the window with 20% of local max height threshold
    pks = peaks(sub_x, sub_y, min_frac=0.20)
    pks = sorted(pks, key=lambda p: p[0])
    vr = float("nan")
    resolved_txt = "unresolved"
    if len(pks) == 2:
        p_lo, p_hi = pks[0], pks[1]
        between = (sub_x >= p_lo[0]) & (sub_x <= p_hi[0])
        if np.any(between):
            vr = float(sub_y[between].min() / min(p_lo[1], p_hi[1]))
            resolved_txt = "resolved" if vr < 0.8 else "barely resolved"
    pos_s = ", ".join(f"{p[0]:.3f}" for p in pks) if pks else "none"
    vr_s = f"{vr:.2f}" if np.isfinite(vr) else "n/a"
    return len(pks), pos_s, vr_s, resolved_txt


def run_langowski(out_dir: Path, seed: int) -> str:
    import matplotlib.pyplot as plt

    from pyrate_ta.fit import maxent as me
    from pyrate_ta.fit.lda import solve_lda

    t0_wall = time.perf_counter()
    t = np.geomspace(1e-6, 1e-1, 150)
    logtau = np.linspace(-5.0, -1.5, 150)
    tau_grid = 10.0**logtau
    A = np.exp(-t[:, None] / tau_grid[None, :])
    rng = np.random.default_rng(seed)

    pairs = [
        ("factor-2 (1 ms, 0.5 ms)", (1e-3, 5e-4)),
        ("factor-3 (1 ms, 0.3333 ms)", (1e-3, 3.333e-4)),
    ]
    sigmas = (1e-3, 1e-4)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    rows: list[tuple[str, str, str, str]] = []
    for r_idx, sig in enumerate(sigmas):
        tag = "primary" if sig == 1e-3 else "sensitivity"
        weights = np.full(t.size, 1.0 / sig)
        for c_idx, (lbl, (t1, t2)) in enumerate(pairs):
            ax = axes[r_idx, c_idx]
            D_clean = (0.5 * np.exp(-t / t1) + 0.5 * np.exp(-t / t2))[:, None]
            Dn = D_clean + rng.normal(0.0, sig, D_clean.shape)
            prob = me.prepare_problem(A, Dn, me.default_prior(Dn, nef=2.0), weights=weights)
            sel = selectors(prob)
            h_me = sel["sol"].h[:, 0]
            res_tik = solve_lda(
                Dn,
                t,
                n_taus=150,
                tau_range=(1e-5, 10.0**-1.5),
                delay_range=(float(t.min()), float(t.max())),
            )
            h_tik = res_tik.S_map[0]

            n_me, pos_me, vr_me, rtxt_me = _langowski_metrics(logtau, h_me, t1, t2)
            n_tk, pos_tk, vr_tk, rtxt_tk = _langowski_metrics(logtau, h_tik, t1, t2)

            ax.plot(
                logtau,
                h_me / max(h_me.max(), 1e-12),
                "C0-",
                label=f"MaxEnt NEF=2 ({n_me} pks, vr={vr_me})",
            )
            ax.plot(
                logtau,
                h_tik / max(h_tik.max(), 1e-12),
                "C1--",
                label=f"Tikhonov L-curve ({n_tk} pks, vr={vr_tk})",
            )
            ax.axvline(np.log10(t1), color="k", ls=":", lw=1.0)
            ax.axvline(np.log10(t2), color="k", ls=":", lw=1.0)
            ax.set_xlim(-3.9, -2.6)
            ax.set_title(f"{lbl} (sigma={sig:g}, {tag})", fontsize=9)
            if r_idx == 1:
                ax.set_xlabel(r"$\log_{10}(\tau/\mathrm{s})$")
            if c_idx == 0:
                ax.set_ylabel("Normalised amplitude")
            ax.legend(fontsize=7)

            rows.append(
                (
                    f"MaxEnt {lbl} sig={sig:g}",
                    "2 resolved",
                    f"{n_me} pks ({pos_me}), vr={vr_me} [{rtxt_me}]",
                    f"{tag}; ASSUMED g1/t/sigma (paper g2 photon counts)",
                )
            )
            rows.append(
                (
                    f"Tikhonov {lbl} sig={sig:g}",
                    "1 (fac-2) / 2 (fac-3)",
                    f"{n_tk} pks ({pos_tk}), vr={vr_tk} [{rtxt_tk}]",
                    f"{tag}; CONTIN stand-in on linear g1",
                )
            )

    fig.suptitle("Langowski & Bryan 1991 Fig. 2 linear (g1) analogue (window [-3.9, -2.6])")
    fig.tight_layout()
    fig.savefig(out_dir / "langowski.png", dpi=130)
    plt.close(fig)

    dt = time.perf_counter() - t0_wall
    return (
        _format_table("Case Langowski 1991 (Macromolecules 24, 6346; g1 analogue)", rows)
        + f"\nRuntime: {dt:.2f} s"
    )


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", default="./maxent_paper_out", help="output directory (default: ./maxent_paper_out)"
    )
    parser.add_argument(
        "--cases",
        default="all",
        help="comma-separated cases from lk06,lk07a,lk07b,bryan,langowski, or 'all'",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="RNG seed for synthetic noise (default: 0)"
    )
    args = parser.parse_args(argv)

    selected = (
        list(ALL_CASES)
        if args.cases.strip().lower() == "all"
        else [c.strip().lower() for c in args.cases.split(",") if c.strip()]
    )
    unknown = set(selected) - set(ALL_CASES)
    if unknown:
        print(f"Unknown case(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2

    import matplotlib

    matplotlib.use("Agg")
    import pymorgan as pm

    pm.apply_style()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "lk06": run_lk06,
        "lk07a": run_lk07a,
        "lk07b": run_lk07b,
        "bryan": run_bryan,
        "langowski": run_langowski,
    }
    blocks: list[str] = []
    for name in selected:
        t0 = time.perf_counter()
        txt = runners[name](out_dir, args.seed)
        dt = time.perf_counter() - t0
        block = f"{txt}\nCase total time: {dt:.2f} s"
        print(block)
        print()
        blocks.append(block)

    (out_dir / "summary.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    print(f"Wrote outputs and summary.txt to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
