"""Sign-unrestricted maximum-entropy inversion of the Laplace transform.

Building blocks for the maximum-entropy (MaxEnt) regularisation of the lifetime
density analysis (LDA).  Nothing here touches the existing Tikhonov path.

Model
-----
``D (Nd x Nv) ~ A (Nd x Nk) @ H (Nk x Nv)``; column ``j`` of ``H`` is the lifetime
distribution at probe ``j``.  With ``T = W A`` (``W = diag(1/sigma_t)``) and
``L = 1/2 ||T h - W d||^2`` the objective maximised per column is Bryan's

.. math:: Q = \\alpha S(h) - L(h),

with the Hobson-Lasenby entropy for positive *and* negative amplitudes

.. math:: S = \\sum_k [\\psi_k - 2 m_k - h_k \\,\\mathrm{asinh}(h_k / 2 m_k)],
          \\quad \\psi = \\sqrt{h^2 + 4 m^2}

(``m_f = m_g = m``).  ``alpha`` is shared by *all* columns ("global"; Lorenz-Fonfria
& Kandori 2006), so the columns are independent for a given ``alpha``.  In the
notation of Lorenz-Fonfria & Kandori, ``lambda = 2 alpha`` (they write
``chi^2 - lambda S``).

Solver
------
``-Q = L - alpha S`` is strictly convex in ``h``, so a Newton iteration with a
backtracking line search converges globally.  The Newton system
``(alpha Psi^-1 + T^T T) dh = -grad`` is solved with the Woodbury identity in the
singular space of ``T = V Sigma U^T`` (Bryan 1990): only ``s x s`` dense solves,
``s`` = number of significant singular values.  Bryan's own sinh representation
``h = 2 m sinh(U u)`` (``f -> psi`` for signed amplitudes) was tried first and
abandoned: it makes the data constraint non-linear in ``u`` and was found to be
orders of magnitude slower for the exponential kernel.  Convergence is judged with
Bryan's statistic ``t`` (zero iff ``Q`` is maximal).
Regularisation strength
-----------------------
Bayesian posterior for ``alpha`` (Gull 1989; Bryan 1990 eqs. 5, 24, 25), with the
same ``f -> psi`` replacement,

.. math:: \\log p(\\alpha|D) = \\tfrac12 \\sum_i \\log\\frac{\\alpha}{\\alpha+\\mu_i}
          + \\hat Q + \\log p(\\alpha),

``mu_i`` the eigenvalues of ``Psi^{1/2} T^T T Psi^{1/2}``.  For independent
columns the log-evidence adds up; the Jeffreys prior ``1/alpha`` enters once.

References
----------
Hobson & Lasenby, MNRAS 298, 905 (1998); Lorenz-Fonfria & Kandori, Appl. Spectrosc.
60, 407 (2006) and 61, 74 (2007); Bryan, Eur. Biophys. J. 18, 165 (1990);
Langowski & Bryan, Macromolecules 24, 6346 (1991).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# sinh/cosh argument clip; exp(50) ~ 5e21 keeps h finite for any sane prior.
_XCLIP = 50.0


# ---------------------------------------------------------------------------
# entropy
# ---------------------------------------------------------------------------
def entropy_s1(h: np.ndarray, m: np.ndarray | float, axis: int = 0) -> np.ndarray:
    """Hobson-Lasenby / Lorenz-Fonfria entropy S1, summed over ``axis`` (<= 0)."""
    h = np.asarray(h, dtype=float)
    m = np.asarray(m, dtype=float)
    x = h / (2.0 * m)
    psi = 2.0 * m * np.sqrt(1.0 + x * x)
    return np.sum(psi - 2.0 * m - h * np.arcsinh(x), axis=axis)


def entropy_grad(h: np.ndarray, m: np.ndarray | float) -> np.ndarray:
    """dS/dh = -asinh(h / 2m)."""
    return -np.arcsinh(np.asarray(h, dtype=float) / (2.0 * np.asarray(m, dtype=float)))


def entropy_psi(h: np.ndarray, m: np.ndarray | float) -> np.ndarray:
    """psi = sqrt(h^2 + 4 m^2); ``d2S/dh2 = -1/psi`` (also the metric ``G = diag(1/psi)``)."""
    h = np.asarray(h, dtype=float)
    m = np.asarray(m, dtype=float)
    return np.sqrt(h * h + 4.0 * m * m)


def default_prior(D: np.ndarray, nef: float = 2.0, n_points: int | None = None) -> np.ndarray:
    """Default a-priori level per probe, ``M0 * 10**(-NEF)`` (Lorenz-Fonfria & Kandori 2007b).

    ``M0_j = max(D_j) - min(D_j)`` (peak-to-peak excursion along the delay axis,
    invariant to sign crossings and constant offsets).  When ``n_points`` is
    given and positive, divides by ``n_points`` (the per-grid-point convention),
    making the total prior mass independent of lifetime grid density.  Returns
    shape ``(Nv,)``.
    """
    arr = np.atleast_2d(np.asarray(D, dtype=float))
    if arr.shape[0] == 1 and np.asarray(D).ndim == 1:
        arr = arr.T
    m0 = arr.max(axis=0) - arr.min(axis=0)
    floor = 1e-3 * float(m0.max()) if np.any(m0 > 0) else 1.0
    m0 = np.where(m0 > 0, m0, floor)
    out = m0 * 10.0 ** (-float(nef))
    if n_points is not None and int(n_points) > 0:
        out = out / int(n_points)
    return out


# ---------------------------------------------------------------------------
# problem set-up
# ---------------------------------------------------------------------------
@dataclass
class MaxEntProblem:
    """Pre-processed problem: SVD of the weighted kernel, data projections, prior."""

    Tw: np.ndarray  # (Nd, Nk) weighted kernel
    U: np.ndarray  # (Nk, s)
    sig: np.ndarray  # (s,)
    b: np.ndarray  # (s, Nv)  V^T W d
    c: np.ndarray  # (Nv,)    part of ||W d||^2 outside range(T)
    m: np.ndarray  # (Nk, Nv) prior level
    dw: np.ndarray  # (Nd, Nv) weighted data

    @property
    def s(self) -> int:
        return int(self.sig.size)

    @property
    def nk(self) -> int:
        return int(self.U.shape[0])

    @property
    def nv(self) -> int:
        return int(self.b.shape[1])

    @property
    def n_data(self) -> int:
        return int(self.dw.size)


def prepare_problem(
    A: np.ndarray,
    D: np.ndarray,
    m: np.ndarray | float,
    weights: np.ndarray | None = None,
    rcond: float = 1e-8,
) -> MaxEntProblem:
    """SVD the weighted kernel once; ``weights`` are ``1/sigma`` per delay (Nd,)."""
    A = np.asarray(A, dtype=float)
    D = np.asarray(D, dtype=float)
    if D.ndim == 1:
        D = D[:, None]
    nd, nk = A.shape
    nv = D.shape[1]
    w = np.ones(nd) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (nd,):
        raise ValueError("weights must have shape (Nd,)")
    Tw = w[:, None] * A
    dw = w[:, None] * D
    V, sig, Ut = np.linalg.svd(Tw, full_matrices=False)
    keep = sig > rcond * sig[0]
    V, sig, U = V[:, keep], sig[keep], Ut[keep].T
    b = V.T @ dw
    c = np.maximum(np.sum(dw * dw, axis=0) - np.sum(b * b, axis=0), 0.0)
    m_arr = np.asarray(m, dtype=float)
    if m_arr.ndim == 0:
        m_arr = np.full((nk, nv), float(m_arr))
    elif m_arr.ndim == 1:
        m_arr = np.broadcast_to(m_arr[None, :], (nk, nv)).copy()
    if m_arr.shape != (nk, nv) or np.any(m_arr <= 0):
        raise ValueError("prior m must be positive and broadcastable to (Nk, Nv)")
    return MaxEntProblem(Tw=Tw, U=U, sig=sig, b=b, c=c, m=m_arr, dw=dw)


# ---------------------------------------------------------------------------
# core evaluation and solver
# ---------------------------------------------------------------------------
def _state(prob: MaxEntProblem, alpha: float, h: np.ndarray, cols=None):
    """Evaluate (psi, S, L, Q, r_s, grad) for ``h`` (``cols``: optional column subset).

    ``grad`` is the gradient of ``-Q = L - alpha S`` with respect to ``h``.
    """
    m = prob.m if cols is None else prob.m[:, cols]
    b = prob.b if cols is None else prob.b[:, cols]
    c = prob.c if cols is None else prob.c[cols]
    psi = np.sqrt(h * h + 4.0 * m * m)
    S = entropy_s1(h, m, axis=0)
    rs = prob.sig[:, None] * (prob.U.T @ h) - b  # (s, n): V^T (T h - d_w)
    L = 0.5 * (np.sum(rs * rs, axis=0) + c)
    grad = prob.U @ (prob.sig[:, None] * rs) + alpha * np.arcsinh(h / (2.0 * m))
    return psi, S, L, alpha * S - L, rs, grad


def _metric(prob: MaxEntProblem, psi: np.ndarray) -> np.ndarray:
    """K_j = U^T diag(psi_j) U, shape (n, s, s)."""
    return np.einsum("ks,kj,kt->jst", prob.U, psi, prob.U, optimize=True)


def _newton_step(
    prob: MaxEntProblem, alpha: float, psi: np.ndarray, grad: np.ndarray
) -> np.ndarray:
    """Solve ``(alpha Psi^-1 + T^T T) dh = -grad`` for every column.

    Woodbury in the singular space (Bryan 1990): with ``P = Psi/alpha`` and
    ``K = U^T Psi U``,  ``H^-1 v = P v - P U S (I + S K S / alpha)^-1 S U^T P v``,
    ``S = diag(sigma)``; the only dense solve is ``s x s`` per column.
    """
    sig = prob.sig
    P = psi / alpha  # (Nk, n)
    Pv = P * grad
    w = sig[:, None] * (prob.U.T @ Pv)  # (s, n)
    K = _metric(prob, psi)
    A = np.eye(prob.s)[None] + (sig[None, :, None] * K * sig[None, None, :]) / alpha
    z = np.linalg.solve(A, w.T[..., None])[..., 0].T  # (s, n)
    Hinv_g = Pv - P * (prob.U @ (sig[:, None] * z))
    return -Hinv_g


def _t_stat(
    prob: MaxEntProblem, alpha: float, h: np.ndarray, psi: np.ndarray, rs: np.ndarray
) -> np.ndarray:
    """Bryan's convergence statistic (zero iff ``Q`` is maximal), in the metric ``Psi``.

    ``t = 2 |alpha dS - dL|^2 / (|alpha dS| + |dL|)^2`` with ``|x|^2 = sum psi x^2``
    (covariant gradients are measured with the inverse metric ``diag(psi)``).
    """
    m = prob.m
    gS = -np.arcsinh(h / (2.0 * m))
    gL = prob.U @ (prob.sig[:, None] * rs)
    a = alpha * gS - gL
    na = np.sqrt(np.sum(psi * a * a, axis=0))
    nS = alpha * np.sqrt(np.sum(psi * gS * gS, axis=0))
    nL = np.sqrt(np.sum(psi * gL * gL, axis=0))
    den = (nS + nL) ** 2
    return np.where(den > 0, 2.0 * na**2 / np.where(den > 0, den, 1.0), 0.0)


@dataclass
class MaxEntSolution:
    """Result of :func:`solve` at one ``alpha``."""

    alpha: float
    h: np.ndarray  # (Nk, Nv) lifetime-resolved amplitudes
    psi: np.ndarray  # (Nk, Nv)
    S: np.ndarray  # (Nv,)
    L: np.ndarray  # (Nv,)
    Q: np.ndarray  # (Nv,)
    t: np.ndarray  # (Nv,) convergence statistic
    converged: np.ndarray  # (Nv,) bool
    n_iter: int
    info: dict = field(default_factory=dict)


def solve(
    prob: MaxEntProblem,
    alpha: float,
    h0: np.ndarray | None = None,
    tol_t: float = 1e-4,
    maxiter: int = 200,
) -> MaxEntSolution:
    """Maximise ``Q = alpha S - L`` for every column.

    ``-Q = L - alpha S`` is strictly convex in ``h`` (``L`` quadratic, ``S''=-1/psi<0``),
    so a Newton iteration with a backtracking line search converges globally.  The
    Newton system is solved in the singular space of the kernel (:func:`_newton_step`).
    Bryan's sinh representation ``h = 2 m sinh(U u)`` makes the data constraint
    non-linear in ``u`` and was found to be extremely stiff for the exponential kernel,
    whereas in ``h`` the constraint is exactly quadratic.
    """
    nk, nv = prob.nk, prob.nv
    h = np.zeros((nk, nv)) if h0 is None else np.array(h0, dtype=float, copy=True)
    psi, S, L, Q, rs, grad = _state(prob, alpha, h)
    converged = np.zeros(nv, dtype=bool)
    n_iter = 0
    for n_iter in range(1, maxiter + 1):
        t = _t_stat(prob, alpha, h, psi, rs)
        converged = t <= tol_t
        active = np.where(~converged)[0]
        if active.size == 0:
            n_iter -= 1
            break
        dh = _newton_step(prob, alpha, psi[:, active], grad[:, active])
        slope = np.sum(grad[:, active] * dh, axis=0)  # < 0 (descent for -Q)
        lam = np.ones(active.size)
        pending = np.ones(active.size, dtype=bool)
        Qa = Q[active]
        for _ in range(40):
            if not np.any(pending):
                break
            idx = np.where(pending)[0]
            h_try = h[:, active[idx]] + lam[idx] * dh[:, idx]
            _, S_t, L_t, Q_t, _, _ = _state(prob, alpha, h_try, cols=active[idx])
            armijo = Qa[idx] - 1e-4 * lam[idx] * slope[idx]  # slope < 0: required gain of Q
            ok = np.isfinite(Q_t) & (Q_t >= armijo - 1e-12 * (1.0 + np.abs(Qa[idx])))
            acc = idx[ok]
            if acc.size:
                cols = active[acc]
                h[:, cols] = h[:, active[acc]] + lam[acc] * dh[:, acc]
                pending[acc] = False
            lam[idx[~ok]] *= 0.5
        sel = active
        psi[:, sel], S[sel], L[sel], Q[sel], rs[:, sel], grad[:, sel] = _state(
            prob, alpha, h[:, sel], cols=sel
        )
        if np.all(pending):  # no column could move: stop (stagnation)
            break
    t = _t_stat(prob, alpha, h, psi, rs)
    return MaxEntSolution(
        alpha=float(alpha),
        h=h,
        psi=psi,
        S=S,
        L=L,
        Q=Q,
        t=t,
        converged=t <= tol_t,
        n_iter=n_iter,
    )


# ---------------------------------------------------------------------------
# Bayesian evidence for alpha
# ---------------------------------------------------------------------------
def eigenvalues_mu(prob: MaxEntProblem, sol: MaxEntSolution) -> np.ndarray:
    """Non-zero eigenvalues ``mu`` of ``Psi^{1/2} T^T T Psi^{1/2}``, shape ``(Nv, s)``.

    They equal the eigenvalues of ``Sigma K Sigma`` (``K = U^T diag(psi) U``), an
    ``s x s`` problem (Bryan 1990, section 2.2).
    """
    K = _metric(prob, sol.psi)
    B = prob.sig[None, :, None] * K * prob.sig[None, None, :]
    return np.maximum(np.linalg.eigvalsh(B), 0.0)


def evidence(prob: MaxEntProblem, sol: MaxEntSolution) -> dict:
    """Per-column quantities of the Bayesian posterior of ``alpha`` at ``sol.alpha``."""
    mu = eigenvalues_mu(prob, sol)
    a = sol.alpha
    ng = np.sum(mu / (a + mu), axis=1)
    logp_col = 0.5 * np.sum(np.log(a / (a + mu)), axis=1) + sol.Q
    return {"mu": mu, "n_good": ng, "log_evidence_col": logp_col}


@dataclass
class AlphaScan:
    """Global (all-column) quantities on an alpha grid, ascending in alpha."""

    alphas: np.ndarray
    S: np.ndarray  # total entropy (<= 0)
    L: np.ndarray  # total L = chi2 / 2
    n_good: np.ndarray  # total N_g = trace of the hat matrix
    log_post: np.ndarray  # global log posterior (Jeffreys prior on alpha)
    t_max: np.ndarray  # worst convergence statistic
    n_unconverged: np.ndarray
    solutions: list[MaxEntSolution] | None = None

    def chi2(self) -> np.ndarray:
        """Total chi-squared ``2 L`` of every scanned solution."""
        return 2.0 * self.L


def _score(prob: MaxEntProblem, sol: MaxEntSolution) -> tuple[float, float, float, float]:
    """(S, L, N_g, log posterior without the alpha prior) summed over all columns."""
    ev = evidence(prob, sol)
    return (
        float(sol.S.sum()),
        float(sol.L.sum()),
        float(ev["n_good"].sum()),
        float(ev["log_evidence_col"].sum()),
    )


def scan_alpha(
    prob: MaxEntProblem,
    alphas: np.ndarray | None = None,
    keep_solutions: bool = False,
    tol_t: float = 1e-4,
    maxiter: int = 200,
    callback=None,
    step_decades: float = 0.25,
    refine: bool = True,
) -> AlphaScan:
    """Solve for many ``alpha`` (large to small, warm-started) and score each.

    With ``alphas=None`` the grid is built adaptively: start at an ``alpha`` that
    leaves ``h = 0`` (``alpha >> sigma_1^2 * 2 m``), step down by ``step_decades``
    and stop once the posterior has peaked and fallen well off (at least 1.5 decades
    below the peak with ``log p`` down by 15), or the solver stops converging.
    ``callback(step, total, message)`` receives ``total = 0`` when the number of steps
    is not known in advance.  With ``refine`` the neighbourhood of the posterior peak is
    resampled on a grid about 5 times finer (the posterior is very sharp when many probes
    contribute).
    """
    rows: list[tuple] = []
    sols: list = []
    hh = None
    if alphas is not None:
        grid = np.sort(np.asarray(alphas, dtype=float))[::-1]
        for k, a in enumerate(grid):
            sol = solve(prob, a, h0=hh, tol_t=tol_t, maxiter=maxiter)
            hh = sol.h
            S, L, ng, lp = _score(prob, sol)
            rows.append((a, S, L, ng, lp - np.log(a), sol.t.max(), int((~sol.converged).sum())))
            sols.append(sol if keep_solutions else None)
            if callback is not None:
                callback(k + 1, grid.size, f"alpha = {a:.3g}")
    else:
        a = 100.0 * prob.sig[0] ** 2 * 2.0 * float(prob.m.max())
        a_floor = a * 1e-18
        k = 0
        while a > a_floor:
            sol = solve(prob, a, h0=hh, tol_t=tol_t, maxiter=maxiter)
            hh = sol.h
            S, L, ng, lp = _score(prob, sol)
            rows.append((a, S, L, ng, lp - np.log(a), sol.t.max(), int((~sol.converged).sum())))
            sols.append(sol if keep_solutions else None)
            k += 1
            if callback is not None:
                callback(k, 0, f"alpha = {a:.3g}")
            lps = np.array([r[4] for r in rows])
            i = int(np.argmax(lps))
            past = (len(rows) - 1 - i) * step_decades
            if past >= 1.5 and lps[-1] < lps[i] - 15.0:
                break
            if rows[-1][6] > 0 and past >= 1.0:
                break
            a *= 10.0**-step_decades
    if alphas is None and refine and len(rows) >= 3:
        # the posterior is sharp when the total number of good observations is large:
        # resolve its peak with a fine local grid (rows are ordered large to small alpha)
        i = int(np.argmax([r[4] for r in rows]))
        if 0 < i < len(rows) - 1:
            fine = np.geomspace(rows[i - 1][0], rows[i + 1][0], 21)
            hh = None
            known = {round(r[0], 12) for r in rows}
            for a in fine:
                if round(a, 12) in known:
                    hh = None
                    continue
                sol = solve(prob, a, h0=hh, tol_t=tol_t, maxiter=maxiter)
                hh = sol.h
                S, L, ng, lp = _score(prob, sol)
                rows.append((a, S, L, ng, lp - np.log(a), sol.t.max(), int((~sol.converged).sum())))
                sols.append(sol if keep_solutions else None)
            order = sorted(range(len(rows)), key=lambda k: -rows[k][0])
            rows = [rows[k] for k in order]
            sols = [sols[k] for k in order]
    rows = rows[::-1]
    sols = sols[::-1]
    arr = np.array(rows, dtype=float)
    return AlphaScan(
        alphas=arr[:, 0],
        S=arr[:, 1],
        L=arr[:, 2],
        n_good=arr[:, 3],
        log_post=arr[:, 4],
        t_max=arr[:, 5],
        n_unconverged=arr[:, 6].astype(int),
        solutions=sols if keep_solutions else None,
    )


def _parabolic_peak(x: np.ndarray, y: np.ndarray, i: int) -> float:
    if i <= 0 or i >= len(x) - 1:
        return float(x[i])
    x0, x1, x2 = x[i - 1], x[i], x[i + 1]
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if den == 0:
        return float(x1)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / den
    if a >= 0:
        return float(x1)
    xp = -b / (2.0 * a)
    return float(np.clip(xp, x0, x2))


def _crossing(x: np.ndarray, f: np.ndarray) -> float | None:
    """Largest-x sign change of ``f`` (linear interpolation in ``x``)."""
    sgn = np.sign(f)
    for i in range(len(x) - 2, -1, -1):
        if sgn[i] != sgn[i + 1] and sgn[i] != 0:
            return float(x[i] - f[i] * (x[i + 1] - x[i]) / (f[i + 1] - f[i]))
    return None


def gcv_scores(scan: AlphaScan, n_data: int) -> np.ndarray:
    """Generalised cross-validation score of every scanned ``alpha`` (Lorenz-Fonfria 2007).

    With the quadratic approximation of the entropy at the solution the hat matrix of
    column ``j`` is ``T (T^T T + alpha Psi^-1)^-1 T^T`` whose trace is ``N_g``, so
    ``GCV = N chi2 / (N - sum_j N_g,j)^2``.
    """
    den = np.maximum(n_data - scan.n_good, 1e-6 * n_data)
    return n_data * scan.chi2() / den**2


def select_alpha(scan: AlphaScan, method: str = "bayes", n_data: int | None = None) -> float:
    """Pick ``alpha`` from a scan.

    ``bayes`` (posterior mode; Bryan 1990), ``gull`` (``-2 alpha S = N_g``), ``chi2``
    (``chi2 = N_data``), ``lcurve`` (corner of ``log(-S)`` against ``log chi2``) or
    ``gcv`` (needs ``n_data``).  Returned in Bryan's convention ``alpha``
    (Lorenz-Fonfria & Kandori's ``lambda`` is ``2 alpha``).
    """
    la = np.log10(scan.alphas)
    if method == "bayes":
        i = int(np.argmax(scan.log_post))
        return float(10 ** _parabolic_peak(la, scan.log_post, i))
    if method == "gull":
        x = _crossing(la, -2.0 * scan.alphas * scan.S - scan.n_good)
        return float(10**x) if x is not None else float(scan.alphas[int(np.argmax(scan.log_post))])
    if method == "chi2":
        if n_data is None:
            raise ValueError("n_data required for method='chi2'")
        x = _crossing(la, scan.chi2() - n_data)
        return float(10**x) if x is not None else float(scan.alphas[0])
    if method == "gcv":
        if n_data is None:
            raise ValueError("n_data required for method='gcv'")
        g = gcv_scores(scan, n_data)
        i = int(np.argmin(g))
        return float(10 ** _parabolic_peak(la, -np.log(g), i))
    if method == "lcurve":
        from .lda import _find_l_curve_corner

        x = np.log10(np.maximum(scan.chi2(), 1e-300))
        y = np.log10(np.maximum(-scan.S, 1e-300))
        return float(scan.alphas[_find_l_curve_corner(x, y, scan.alphas)])
    raise ValueError(f"unknown method {method!r}")


# ---------------------------------------------------------------------------
# noise level
# ---------------------------------------------------------------------------
def _mp_median(beta: float) -> float:
    """Median of the Marchenko-Pastur distribution with aspect ratio ``beta`` (<= 1)."""
    from scipy.integrate import quad
    from scipy.optimize import brentq

    lo, hi = (1.0 - np.sqrt(beta)) ** 2, (1.0 + np.sqrt(beta)) ** 2

    def pdf(x: float) -> float:
        return np.sqrt(max((hi - x) * (x - lo), 0.0)) / (2.0 * np.pi * beta * x)

    def cdf(x: float) -> float:
        return quad(pdf, lo, x, limit=200)[0]

    return float(brentq(lambda x: cdf(x) - 0.5, lo + 1e-12, hi - 1e-12))


def estimate_noise(D: np.ndarray, t: np.ndarray | None = None, t0: float = 0.0) -> float:
    """Standard deviation of the (white) noise of a data matrix ``D (Nd, Nv)``.

    Uses the pre-``t0`` baseline if at least three delays precede ``t0`` (pooled over
    all probes), otherwise the median singular value of ``D`` (Gavish & Donoho 2014,
    which assumes white noise and a low-rank signal).
    """
    D = np.atleast_2d(np.asarray(D, dtype=float))
    if t is not None:
        base = np.asarray(t) < t0
        if int(base.sum()) >= 3:
            return float(np.std(D[base]))
    n, p = D.shape
    big, small = max(n, p), min(n, p)
    sv = np.linalg.svd(D, compute_uv=False)
    mu = _mp_median(small / big)
    return float(np.median(sv) / np.sqrt(big * mu))


# ---------------------------------------------------------------------------
# noise-induced error (Lorenz-Fonfria & Kandori 2007, eq. 10, quadratic approximation)
# ---------------------------------------------------------------------------
def noise_response(prob: MaxEntProblem, sol: MaxEntSolution) -> np.ndarray:
    """``G_j = (T^T T + alpha Psi_j^-1)^-1 T^T`` for every column, shape ``(Nv, Nk, Nd)``.

    The linearised response ``dh = G dd_w`` of the MaxEnt solution to a perturbation of
    the weighted data (LK07 eq. 10 with ``lambda B -> alpha Psi^-1``).
    """
    TtT = prob.Tw.T @ prob.Tw
    out = np.empty((prob.nv, prob.nk, prob.Tw.shape[0]))
    for j in range(prob.nv):
        H = TtT + np.diag(sol.alpha / sol.psi[:, j])
        out[j] = np.linalg.solve(H, prob.Tw.T)
    return out


# ---------------------------------------------------------------------------
# posterior covariance and averaging over alpha (Bryan 1990, eq. 23 & sec. 2.5)
# ---------------------------------------------------------------------------
def covariance(prob: MaxEntProblem, sol: MaxEntSolution, j: int) -> np.ndarray:
    """Gaussian-approximation covariance ``-(grad grad Q)^-1`` of column ``j`` (Nk x Nk).

    ``(alpha Psi^-1 + U Sigma^2 U^T)^-1 = Psi/alpha - Psi U (alpha^2 Sigma^-2 + alpha K)^-1 U^T Psi``.
    """
    psi = sol.psi[:, j]
    a = sol.alpha
    PU = psi[:, None] * prob.U
    K = prob.U.T @ PU
    inner = np.linalg.inv(a * a * np.diag(1.0 / prob.sig**2) + a * K)
    return np.diag(psi) / a - PU @ inner @ PU.T


def covariance_diag(prob: MaxEntProblem, sol: MaxEntSolution) -> np.ndarray:
    """Diagonal of ``-(grad grad Q)^-1`` for every column, shape ``(Nk, Nv)``.

    This is the Bayesian posterior variance under the Gaussian approximation (Bryan 1990,
    eq. 23 with ``f -> psi``).  Neighbouring lifetimes are strongly anticorrelated
    (Langowski & Bryan 1991), so single-point standard deviations overestimate the scatter
    of integrated band areas; quote areas over a lifetime window where quantitative
    uncertainties are needed.
    """
    a = sol.alpha
    K = _metric(prob, sol.psi)  # (Nv, s, s)
    base = (a * a) * np.diag(1.0 / prob.sig**2)
    inner = np.linalg.inv(base[None, :, :] + a * K)  # (Nv, s, s)
    PU = sol.psi.T[:, :, None] * prob.U[None, :, :]  # (Nv, Nk, s)
    diag_sub = np.sum((PU @ inner) * PU, axis=2).T  # (Nk, Nv)
    return np.maximum(sol.psi / a - diag_sub, 0.0)


def average_over_alpha(scan: AlphaScan) -> tuple[np.ndarray, np.ndarray, float]:
    """Average the MaxEnt solutions over the Bayesian posterior of ``alpha`` (Bryan 1990, sec. 2.5).

    Integrates ``h_hat(alpha) p(alpha|D) d alpha = h_hat(alpha) p_q(alpha) d ln alpha``
    with trapezoid weights on the log-alpha grid (``scan.log_post`` already carries the
    Jeffreys prior ``-ln alpha``).  When many probes contribute, the posterior is sharp and
    the average is close to the mode.

    Returns ``(h_bar, weights, alpha_mean)``.
    """
    if scan.solutions is None or any(s is None for s in scan.solutions):
        raise ValueError("scan_alpha(..., keep_solutions=True) required")
    x = np.log(scan.alphas)
    log_int = scan.log_post + x
    integrand = np.exp(log_int - float(np.max(log_int)))
    if x.size == 1:
        trap = np.ones(1, dtype=float)
    else:
        dx = np.diff(x)
        trap = np.empty_like(x)
        trap[0] = 0.5 * dx[0]
        trap[-1] = 0.5 * dx[-1]
        if x.size > 2:
            trap[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    raw = integrand * trap
    total = float(np.sum(raw))
    weights = raw / total if total > 0 else np.full_like(raw, 1.0 / raw.size)
    h_stack = np.stack([s.h for s in scan.solutions], axis=0)
    h_bar = np.tensordot(weights, h_stack, axes=(0, 0))
    alpha_mean = float(np.exp(np.sum(weights * x)))
    return h_bar, weights, alpha_mean
