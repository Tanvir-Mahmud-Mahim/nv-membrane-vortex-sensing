"""Synthetic-measurement test: can NV data recover the vortex drag eta_v,
the pinning stiffness kp and hence the per-vortex resonator loss?

Noisy data along a line across one vortex are generated with the finite core
and the full NV spin model (zero-field splitting plus the local field):
  image     : time-averaged B.n (thermal blur included), 20 uT per point
  relaxation: 31 points, 10 % error, thermal average over the vortex cloud
  echo      : Hahn-echo decay rate at 8 points, 10 % error, used as a value
              between 1e4 and 2e7 1/s and as a one-sided bound otherwise.
Free parameters of the fit: h, eta_v, kp. Modes of the relaxation data:
  simple : total rate, read with Eq. (4) at 2.87 GHz (field ignored)
  total  : total rate, read with the full spin model
  lines  : the two NV transitions measured separately, full spin model
The main runs use the image and the relaxation rates only. Extra runs:
  lines_echo      : echo data added, decaying as in Eq. (5)
  lines_fast_echo : echo decays 10 times faster (as hopping between pinning
                    sites can cause) while the fit still assumes Eq. (5)
  wrong_lambda    : 70 nm true, 50 nm in the fit
  no_core_fit     : fit without the vortex core
Output: data/inference.json
Usage: python scripts/06_inference.py
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
from scipy.optimize import least_squares, brentq
from functools import lru_cache
from scipy.ndimage import map_coordinates
import params as P
import physics as ph

T = P.T_MEAS_K
kT = P.KB * T
wnv = 2 * np.pi * P.F_NV_HZ
wres = 2 * np.pi * P.F_RES_HZ
n = ph.nv_axis(P.NV_THETA_DEG, P.NV_PHI_DEG)
d = P.THICKNESS_NM * 1e-9
G2 = 3 * P.GAMMA_E**2 / 4
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(8)
gh_w = gh_w / gh_w.sum()
rr = np.linspace(0, 1.6e-6, 2401)
H_GRID = np.arange(30e-9, 90.1e-9, 2e-9)


FR = ph.nv_frame(P.NV_THETA_DEG)


@lru_cache(maxsize=None)
def tables(lam, form=None):
    tab = np.array([ph.vortex_radial(rr, hh, lam, d, form) for hh in H_GRID])
    return tab, line_tables(tab)


GX = np.arange(-600e-9, 600.1e-9, 5e-9)
GY = np.arange(0, 600.1e-9, 5e-9)


def line_tables(tab):
    """Strength (kp = 0) and frequency of both NV lines on a grid of height
    and relative position, from the full spin model (symmetric in y)."""
    X, Y = np.meshgrid(GX, GY, indexing="ij")
    out = []
    for rad in tab:
        _, _, _, Bv, Gv = fields(rad, X, Y)
        out.append(ph.nv_line_rates(Bv, Gv, T, 1.0, 0.0, FR))   # eta = 1
    return np.array(out)                       # (nh, 4, nx, ny)


def line_at(lt, h, dx, dy, eta, kp):
    i = int(np.clip(np.searchsorted(H_GRID, h) - 1, 0, len(H_GRID) - 2))
    f = (h - H_GRID[i]) / (H_GRID[i + 1] - H_GRID[i])
    a = (1 - f) * lt[i] + f * lt[i + 1]
    c = np.array([(dx - GX[0]) / 5e-9, np.abs(dy) / 5e-9])
    r1, r2, f1, f2 = (map_coordinates(q, c, order=1, mode="nearest") for q in a)
    far = (np.abs(dx) > 590e-9) | (np.abs(dy) > 590e-9)
    for r, fr in ((r1, f1), (r2, f2)):
        w = 2 * np.pi * fr
        r *= eta * w**2 / (kp**2 + (w * eta) ** 2)     # from eta = 1, kp = 0
        r[far] = 0
    return r1, r2


def radial_at(tab, h):
    i = np.clip(np.searchsorted(H_GRID, h) - 1, 0, len(H_GRID) - 2)
    f = (h - H_GRID[i]) / (H_GRID[i + 1] - H_GRID[i])
    return (1 - f) * tab[i] + f * tab[i + 1]


def fields(rad, dx, dy):
    """B.n, g_perp, g_par at relative positions (arrays)."""
    r = np.hypot(dx, dy)
    Bz, Br, dBz, dBr = (np.interp(r, rr, rad[k]) for k in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(r > 0, dx / r, 1.0); s = np.where(r > 0, dy / r, 0.0)
        Bro = np.where(r > 1e-12, Br / np.where(r > 1e-12, r, 1), dBr)
    Bx, By = Br * c, Br * s
    Gm = np.array([[dBr * c * c + Bro * s * s, (dBr - Bro) * c * s],
                   [(dBr - Bro) * c * s, dBr * s * s + Bro * c * c],
                   [dBz * c, dBz * s]])
    par = np.einsum("i,ij...->j...", n, Gm)
    gpar = (par**2).sum(0)
    gperp = (Gm**2).sum((0, 1)) - gpar
    return (n[0] * Bx + n[1] * By + n[2] * Bz, gperp, gpar,
            np.array([Bx, By, Bz]), Gm)


def echo_rate(sigB2, tc):
    a = P.GAMMA_E**2 * sigB2 * tc**2
    f = lambda t: a * (t / tc - 3 + 4 * np.exp(-t / (2 * tc)) - np.exp(-t / tc)) - 1
    hi = tc
    while f(hi) < 0:
        hi *= 4
    return 1.0 / brentq(f, 1e-18, hi)


XD = np.linspace(-400e-9, 400e-9, 81)      # DC image points
XT = np.linspace(-300e-9, 300e-9, 31)      # T1 points
XE = np.array([-40e-9, -15e-9, 0.0, 20e-9, 80e-9, 120e-9, 200e-9, 300e-9])   # echo points


def model(theta, tab, mode):
    tab, lt = tab
    h, leta, lkp = theta
    eta, kp = np.exp(leta), np.exp(lkp)
    rad = radial_at(tab, h)
    sig = min(np.sqrt(kT / kp), 250e-9)
    ux = sig * gh_x[:, None]; uy = sig * gh_x[None, :]
    W = gh_w[:, None] * gh_w[None, :]
    def at(xs):
        return fields(rad, xs[:, None, None] - ux, 0 * xs[:, None, None] - uy)
    bdc = (at(XD)[0] * W).sum((1, 2))
    _, gp, _, Bv, Gv = at(XT)
    if mode == "simple":
        r1 = G2 * ph.Sx_harmonic(wnv, T, eta, kp) * (gp * W).sum((1, 2))
    else:
        a, b_ = line_at(lt, h, np.broadcast_to(XT[:, None, None] - ux, (len(XT), 8, 8)), np.broadcast_to(-uy, (len(XT),) + (8, 8)), eta, kp)
        a, b_ = (a * W).sum((1, 2)), (b_ * W).sum((1, 2))
        r1 = np.concatenate([a, b_]) if mode == "lines" else 1.5 * (a + b_)
    _, _, gqE, _, _ = fields(rad, XE, 0 * XE)
    er = np.array([echo_rate(g * kT / kp, eta / kp) for g in gqE])
    return bdc, r1, er


def run(kp_true, lam_true, lam_fit, ntrial, seed, mode, fit_form=None,
        echo_factor=1.0):
    rng = np.random.default_rng(seed)
    tab_t, tab_f = tables(lam_true), tables(lam_fit, fit_form)
    th_true = np.array([P.NV_HEIGHT_NM * 1e-9, np.log(P.ETA_V), np.log(kp_true)])
    b0, r0, e0 = model(th_true, tab_t, 'total' if mode == 'simple' else mode)
    e0 = e0 * (echo_factor or 1.0)
    use_e = (e0 > 1e4) & (e0 < 2e7)
    res = []
    for k in range(ntrial):
        bd = b0 + rng.normal(0, 20e-6, b0.size)
        rd = r0 * (1 + 0.1 * rng.standard_normal(r0.size))
        ed = e0 * (1 + 0.1 * rng.standard_normal(e0.size))
        def resid(th):
            b, r, e = model(th, tab_f, mode)
            out = [(b - bd) / 20e-6, (np.log(np.abs(r) + 1e-30) - np.log(np.abs(rd))) / 0.1]
            if not echo_factor:            # echo data not used
                return np.concatenate(out)
            if use_e.any():
                out.append((np.log(e[use_e]) - np.log(ed[use_e])) / 0.1)
            # censored echo points: below the intrinsic floor (not detected)
            # or faster than the shortest echo time (fully dephased)
            lo, hi = ~use_e & (e0 <= 1e4), ~use_e & (e0 >= 2e7)
            if lo.any():
                out.append(np.clip(np.log(e[lo] / 1e4), 0, None) / 0.1)
            if hi.any():
                out.append(np.clip(np.log(2e7 / e[hi]), 0, None) / 0.1)
            return np.concatenate(out)
        best = None
        for lk0 in (np.log(1e-7), np.log(1e-4)):
            x0 = np.array([60e-9, np.log(P.ETA_V) + 0.7, lk0])
            try:
                s = least_squares(resid, x0, x_scale=[1e-8, 1, 1],
                                  bounds=([32e-9, np.log(1e-17), np.log(1e-10)],
                                          [88e-9, np.log(1e-12), np.log(1e-1)]))
            except Exception:
                continue
            if best is None or s.cost < best.cost:
                best = s
        h, le, lk = best.x
        eta, kp = np.exp(le), np.exp(lk)
        iq = ph.per_vortex_inverse_Q(wres, eta, kp, 2 / np.pi, 1, P.CPW_W_UM * 1e-6, P.CPW_Z0)
        res.append(dict(h=h, eta=eta, kp=kp, invQ=iq, chi2=2 * best.cost / best.fun.size))
    iq_true = ph.per_vortex_inverse_Q(wres, P.ETA_V, kp_true, 2 / np.pi, 1, P.CPW_W_UM * 1e-6, P.CPW_Z0)
    q = lambda key: np.percentile([r[key] for r in res], [16, 50, 84]).tolist()
    return dict(mode=mode, kp_true=kp_true, lam_true=lam_true, lam_fit=lam_fit,
                echo_factor=echo_factor, echo_points_used=int(use_e.sum()) if echo_factor else 0, eta_true=P.ETA_V,
                invQ_true=iq_true, h=q("h"), eta=q("eta"), kp=q("kp"),
                invQ=q("invQ"), trials=res)


KPS = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3]
# (name, mode, kp, true lambda, core in the fit, trials, echo factor);
# echo factor 0: echo data not used, 1: as in Eq. (5), 10: ten times faster
JOBS = [(m, m, kp, 50e-9, None, 20, 0.0) for m in ("lines", "total", "simple") for kp in KPS]
JOBS += [("lines_echo", "lines", kp, 50e-9, None, 20, 1.0) for kp in KPS]
JOBS += [("lines_fast_echo", "lines", kp, 50e-9, None, 20, 10.0) for kp in KPS]
JOBS += [("wrong_lambda", "lines", kp, 70e-9, None, 10, 0.0) for kp in (1e-7, 1e-5, 3e-4)]
JOBS += [("no_core_fit", "lines", kp, 50e-9, ph.point, 10, 0.0) for kp in (1e-7, 1e-5, 3e-4)]


def job(a):
    key, mode, kp, lt, form, nt, ef = a
    r = run(kp, lt, 50e-9, nt, 100 + int(1000 * np.log10(kp) % 977), mode, form, ef)
    return key, r


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    for a in JOBS:
        key, r = job(a)
        out.setdefault(key, []).append(r)
        print(f"{key:12s} kp={r['kp_true']:.0e}: kp/true={r['kp'][1]/r['kp_true']:.3f} "
              f"[{r['kp'][0]/r['kp_true']:.2f},{r['kp'][2]/r['kp_true']:.2f}] "
              f"eta/true={r['eta'][1]/P.ETA_V:.3f} loss/true={r['invQ'][1]/r['invQ_true']:.3f} "
              f"[{r['invQ'][0]/r['invQ_true']:.3f},{r['invQ'][2]/r['invQ_true']:.3f}] "
              f"h={r['h'][1]*1e9:.1f} nm echo={r['echo_points_used']} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(out, open("data/inference.json", "w"), indent=1)
    print("DONE")
