"""Direct field cooling with pyTDGL: cooling rate, film size, hole arrangement.
(Magnetic screening is treated in 09_screening.py.)

The pulse protocol of script 01 is replaced by a real cooling ramp: the field
is held fixed while the local parameter eps = Tc/T - 1 (reduced units, 1 at
the final temperature) rises linearly from 0.02 to 1 during t_ramp, starting
from small random order-parameter noise. Usage:
    python scripts/08_cooling_ramp.py <case> ...
Case name: <geometry>_r<B/Bphi>_t<ramp>_s<seed>[_L<size um>]
geometry: bare, anti15, anti20, tri15 (triangular lattice)
"""
import sys, time, json, os, re
sys.path.insert(0, ".")
import numpy as np
import tdgl
from tdgl.geometry import box, circle
from tdgl_common import hole_centers, vortices_on_mesh
import params as P
from scipy.interpolate import LinearNDInterpolator

XI = P.XI_0_NM * 1e-3


def device(geom, L):
    edge = P.MESH_EDGE
    lam, d = P.LAMBDA_0_NM * 1e-3, P.THICKNESS_NM * 1e-3
    layer = tdgl.Layer(coherence_length=XI, london_lambda=lam, thickness=d,
                       conductivity=P.SIGMA_N * 1e-6, gamma=P.GAMMA_TDGL)
    film = tdgl.Polygon("film", points=box(L, L)).resample(401).buffer(0)
    D = {"bare": 0, "anti15": .15, "anti20": .20, "tri15": .15}[geom]
    if geom == "bare":
        C = []
    elif geom == "tri15":                # triangular lattice, same hole density
        a = P.PITCH * np.sqrt(2 / np.sqrt(3)); b = a * np.sqrt(3) / 2
        C = [(i * a + (j % 2) * a / 2 - a / 4, (j - .5) * b) for i in range(-9, 10)
             for j in range(-9, 10)]
        m = L / 2 - 0.18
        C = [c for c in C if abs(c[0]) <= m and abs(c[1]) <= m]
    else:
        C = hole_centers(P.PITCH, w=L, l=L)
    n = max(24, int(np.pi * D / (edge * .8)))
    H = [tdgl.Polygon(f"hole{i}", points=circle(D / 2, center=c, points=n)
                      ).resample(n).buffer(0) for i, c in enumerate(C)]
    dev = tdgl.Device("f", layer=layer, film=film, holes=H, length_units="um")
    dev.make_mesh(max_edge_length=edge, smooth=100)
    return dev, C, D


def census(dev, C, D, psi):
    cen, sg = vortices_on_mesh(dev.mesh.sites, dev.mesh.elements, psi)
    Ic = LinearNDInterpolator(dev.mesh.sites * XI, np.exp(1j * np.angle(psi)))
    th = np.linspace(0, 2 * np.pi, 361); w = []
    for hx, hy in C:
        r = Ic(hx + (D / 2 + .04) * np.cos(th), hy + (D / 2 + .04) * np.sin(th))
        w.append(int(np.rint(np.sum(np.angle(r[1:] / r[:-1])) / (2 * np.pi))))
    return cen * XI, sg, w


def run(name):
    m = re.match(r"([a-z]+\d*)_r([\d.]+)_t(\d+)_s(\d+)(?:_L([\d.]+))?$", name)
    geom, r, tr, s = m[1], float(m[2]), float(m[3]), int(m[4])
    L = float(m[5]) if m[5] else 2.0
    t0 = time.time()
    dev, C, D = device(geom, L)
    B = r * P.B_PHI_MT
    def eps(rr, *, t, vectorized=True):
        return np.full(len(rr), min(1.0, 0.02 + 0.98 * t / tr))
    kw = dict(field_units="mT", current_units="uA", save_every=100000, progress_interval=0)
    sd = tdgl.solve(dev, tdgl.SolverOptions(solve_time=.01, **kw), applied_vector_potential=B)
    rng = np.random.default_rng(s)
    k = len(dev.mesh.sites)
    sd.tdgl_data.psi[:] = 1e-2 * (rng.normal(size=k) + 1j * rng.normal(size=k))
    o = tdgl.SolverOptions(solve_time=tr + 250, **kw)
    sol = tdgl.solve(dev, o, applied_vector_potential=B, disorder_epsilon=eps, seed_solution=sd)
    psi = sol.tdgl_data.psi
    v, sg, w = census(dev, C, D, psi)
    out = dict(name=name, geom=geom, B_over_Bphi=r, B_mT=B, ramp_tau=tr, seed=s, L_um=L,
               n_holes=len(C), hole_diam_um=D,
               applied_quanta=B * 1e-3 * (L * 1e-6)**2 / P.PHI0, hole_quanta=w,
               hole_centers_um=np.array(C).reshape(-1, 2).tolist(),
               interstitial_um=v.tolist(), interstitial_sign=sg.tolist(),
               runtime_s=time.time() - t0)
    os.makedirs("data/cooling_ramp", exist_ok=True)
    np.savez(f"data/cooling_ramp/{name}.npz", sites=dev.mesh.sites * XI, psi=psi,
             elements=dev.mesh.elements)
    json.dump(out, open(f"data/cooling_ramp/{name}.json", "w"), indent=1)
    print(name, "holes", sum(w), "max", max(w or [0]), "inter", len(v), "sum sign", sum(sg),
          "applied %.0f" % out["applied_quanta"], "%.0f s" % out["runtime_s"], flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
