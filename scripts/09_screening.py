"""Field cooling with and without magnetic screening.

Own finite-difference TDGL solver (gauge-invariant links) coupled to the
magnetic field of the sheet current of a thin film. In reduced units (length
xi, field Bc2, order parameter of the cold film):
    d psi/dt = (grad - iA)^2 psi + (eps - |psi|^2) psi
    dA_ind/dt = s [ j_s - Lam k A_ind ]          (Fourier space, k = |k|)
At rest j_s = Lam k A_ind, which is the exact field of a current sheet with
Pearl length Lam = 2 lambda^2/d. Lam = inf switches screening off. Cooling:
eps rises linearly from 0.02 to 1 in `ramp`, from small random noise, at fixed
applied field. All runs then relax for `hold`.
Usage: python scripts/09_screening.py   -> data/screening.json, screening_maps.npz
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
from numba import njit
from scipy.fft import rfft2, irfft2, fftfreq, rfftfreq
import params as P

XI = P.XI_0_NM


@njit(cache=True, fastmath=True)
def step_psi(p, q, Ax, Ay, M, eps, dt, h, jx, jy):
    """One explicit step; zero normal current at every film edge. Also returns
    the sheet supercurrent on the links."""
    n, m = p.shape
    c = 1 / (h * h)
    for i in range(1, n - 1):
        for j in range(1, m - 1):
            if not M[i, j]:
                q[i, j] = 0; jx[i, j] = 0; jy[i, j] = 0
                continue
            z = p[i, j]; s = 0j
            jx[i, j] = 0; jy[i, j] = 0
            if M[i + 1, j]:
                u = p[i + 1, j] * np.exp(-1j * h * Ax[i, j]); s += u - z
                jx[i, j] = (z.conjugate() * u).imag / h
            if M[i - 1, j]:
                s += p[i - 1, j] * np.exp(1j * h * Ax[i - 1, j]) - z
            if M[i, j + 1]:
                u = p[i, j + 1] * np.exp(-1j * h * Ay[i, j]); s += u - z
                jy[i, j] = (z.conjugate() * u).imag / h
            if M[i, j - 1]:
                s += p[i, j - 1] * np.exp(1j * h * Ay[i, j - 1]) - z
            q[i, j] = z + dt * (c * s + (eps - abs(z)**2) * z)


def setup(L_um, holes, D, h):
    film = L_um * 1e3 / XI
    N = 256 if film / h < 128 else 384
    x = (np.arange(N) - N / 2 + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    M = (abs(X) < film / 2) & (abs(Y) < film / 2)
    for hx, hy in holes:
        M &= np.hypot(X - hx * 1e3 / XI, Y - hy * 1e3 / XI) > D * 1e3 / XI / 2
    return N, x, X, Y, M


def count(p, x, M, holes, D):
    """Winding on rings 40 nm outside holes, and on all full plaquettes."""
    ph = np.angle(p); w = lambda a: np.angle(np.exp(1j * a))
    f = M[:-1, :-1] & M[1:, :-1] & M[1:, 1:] & M[:-1, 1:]
    W = (w(ph[1:, :-1] - ph[:-1, :-1]) + w(ph[1:, 1:] - ph[1:, :-1])
         + w(ph[:-1, 1:] - ph[1:, 1:]) + w(ph[:-1, :-1] - ph[:-1, 1:])) / (2 * np.pi)
    W = np.where(f, np.rint(W), 0)
    i, j = np.nonzero(W)
    hx = x[1] - x[0]
    v = np.c_[x[i] + hx / 2, x[j] + hx / 2] * XI * 1e-3
    from scipy.interpolate import RegularGridInterpolator as RGI
    I = RGI((x, x), np.exp(1j * ph) * M, bounds_error=False, fill_value=0)
    th = np.linspace(0, 2 * np.pi, 241); q = []
    for a, b in holes:
        r = (D / 2 + .04) * 1e3 / XI
        z = I(np.c_[a * 1e3 / XI + r * np.cos(th), b * 1e3 / XI + r * np.sin(th)])
        q.append(int(np.rint(np.sum(np.angle(z[1:] / z[:-1])) / (2 * np.pi))))
    return q, v, W[i, j]


def cool(holes, D, r, Lam_nm, seed, L_um=2.0, ramp=400., hold=400., h=0.4, dt=0.02):
    N, x, X, Y, M = setup(L_um, holes, D, h)
    b = r * P.B_PHI_MT * 1e-3 / P.HC2_0_T
    Lam = None if np.isinf(Lam_nm) else Lam_nm / XI
    ax = -b * Y / 2; ay = b * X / 2         # at links: shift leaves curl exact
    rng = np.random.default_rng(seed)
    p = 1e-2 * (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) * M
    q = np.zeros_like(p); jx = np.zeros((N, N)); jy = np.zeros((N, N))
    Kx, Ky = np.meshgrid(2 * np.pi * fftfreq(N, h), 2 * np.pi * rfftfreq(N, h), indexing="ij")
    k = np.hypot(Kx, Ky); s = 1.0
    Ix = np.zeros((N, N)); Iy = np.zeros((N, N))
    axk = np.zeros(k.shape, complex); ayk = axk.copy()
    nst = int((ramp + hold) / dt)
    for n in range(nst):
        eps = min(1., .02 + .98 * n * dt / ramp)
        step_psi(p, q, ax + Ix, ay + Iy, M, eps, dt, h, jx, jy)
        p, q = q, p
        if Lam is not None:
            den = 1 + dt * s * Lam * k
            axk = (axk + dt * s * rfft2(jx)) / den
            ayk = (ayk + dt * s * rfft2(jy)) / den
            axk[0, 0] = ayk[0, 0] = 0
            Ix = irfft2(axk, (N, N)); Iy = irfft2(ayk, (N, N))
    hq, v, sg = count(p, x, M, holes, D)
    res = 0.0
    if Lam is not None:                       # residual of the static field law
        # project to the transverse part (longitudinal part is pure gauge)
        fx, fy = rfft2(jx), rfft2(jy); k2 = np.where(k > 0, k, 1)
        tj = (Kx * fy - Ky * fx) / k2; ta = (Kx * ayk - Ky * axk) / k2 * Lam * k
        res = float(np.sqrt(np.sum(abs(tj - ta)**2) / np.sum(abs(tj)**2)))
    return dict(holes=hq, inter=v.tolist(), sign=sg.tolist(), residual=res), p, x


def square(L=2.0, a=.5):
    from math import floor
    n = floor((L - .36) / a) + 1
    c = (np.arange(n) - (n - 1) / 2) * a
    return [(u, v) for u in c for v in c]


def triangular(L=2.0):
    """Triangular lattice with the same hole density as square()."""
    a = .5 * np.sqrt(2 / np.sqrt(3)); b = a * np.sqrt(3) / 2; m = L / 2 - .18
    c = [(i * a + (j % 2) * a / 2 - a / 4, (j - .5) * b) for i in range(-9, 10) for j in range(-9, 10)]
    return [q for q in c if abs(q[0]) <= m and abs(q[1]) <= m]


def shielding_check():
    """Flux-free 2 um film in a weak field (1 mT): field at the film center
    divided by the applied field, and the same with screening off."""
    h, dt = 0.4, 0.02; res = {}
    for Lam_nm in (110., 33.):
        N, x, X, Y, M = setup(2.0, [], 0., h); Lam = Lam_nm / XI; b = 1e-3 / P.HC2_0_T
        ax, ay = -b * Y / 2, b * X / 2; p = M.astype(complex); q = np.zeros_like(p)
        jx = np.zeros((N, N)); jy = jx.copy(); Ix = jx.copy(); Iy = jx.copy()
        Kx, Ky = np.meshgrid(2 * np.pi * fftfreq(N, h), 2 * np.pi * rfftfreq(N, h), indexing="ij")
        k = np.hypot(Kx, Ky); axk = np.zeros(k.shape, complex); ayk = axk.copy()
        for _ in range(15000):
            step_psi(p, q, ax + Ix, ay + Iy, M, 1., dt, h, jx, jy); p, q = q, p
            den = 1 + dt * Lam * k
            axk = (axk + dt * rfft2(jx)) / den; ayk = (ayk + dt * rfft2(jy)) / den
            Ix, Iy = irfft2(axk, (N, N)), irfft2(ayk, (N, N))
        i = N // 2
        curl = (Iy[i + 1, i] - Iy[i, i] - Ix[i, i + 1] + Ix[i, i]) / h
        res[f"{Lam_nm:.0f}"] = float(1 + curl / b)
    json.dump(res, open("data/screening_check.json", "w")); print("B(center)/B(applied)", res)


def other_geometries():
    out = []
    for nm, H, L_um in (("triangular", triangular(), 2.0), ("3 um film", square(3.0), 3.0)):
        for s in (1, 2):
            for Lm in (float("inf"), 110.):
                o, p, x = cool(H, .15, 1.5, Lm, s, L_um=L_um)
                o.update(name=nm, n_holes=len(H), L_um=L_um, r=1.5, seed=s, Lam_nm=None if np.isinf(Lm) else Lm)
                out.append(o); json.dump(out, open("data/screening_geometry.json", "w"), indent=1)
                print(nm, len(H), "holes, Lam", Lm, "seed", s, "in holes", sum(o["holes"]), "inter", len(o["inter"]), "res %.4f" % o["residual"], flush=True)


if __name__ == "__main__":
    out = []; maps = {}
    inf = float("inf")
    jobs = [("150 nm holes", square(), .15, 1.5, Lm, s) for s in (1, 2, 3, 4)
            for Lm in (inf, 110., 33.)]
    jobs += [("no holes", [], 0., 1.5, Lm, s) for s in (1, 2) for Lm in (inf, 110., 33.)]
    jobs += [("150 nm holes", square(), .15, r, Lm, s) for r in (1., 2.)
             for s in (1, 2) for Lm in (inf, 110.)]
    for nm, H, D, r, Lm, s in jobs:
        t0 = time.time()
        o, p, x = cool(H, D, r, Lm, s)
        o.update(name=nm, r=r, Lam_nm=None if np.isinf(Lm) else Lm, seed=s)
        out.append(o)
        if s == 1 and r == 1.5:
            maps[f"{nm}|{Lm}"] = abs(p); maps["x_um"] = x * XI * 1e-3
        print(nm, "r", r, "Lam", Lm, "seed", s, "holes", sum(o["holes"]), "max",
              max(o["holes"] or [0]), "inter", len(o["inter"]), "res %.3f" % o["residual"],
              "%.0f s" % (time.time() - t0), flush=True)
        json.dump(out, open("data/screening.json", "w"), indent=1)
        np.savez_compressed("data/screening_maps.npz", **maps)
    other_geometries()
    shielding_check()
