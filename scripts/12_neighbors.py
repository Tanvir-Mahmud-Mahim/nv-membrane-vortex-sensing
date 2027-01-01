"""Do forces between vortices spoil the loss reading?

Pair energy of two straight vortices in a London film of thickness d (exact,
including the stray field), V(k) = Phi0^2/(mu0 lambda^2) [ d/tau^2
+ 2/(lambda^2 tau^3 k (tau + k coth(tau d/2))) ]. It falls off as
Phi0^2/(pi mu0 r) far away. The finite core enters through its form factor.
For the simulated films we build the stiffness matrix K of all vortices,
with flux in holes held fixed (the force from the hole edge itself is left
out), and solve (K - i w eta) u = F.
Compared are (i) the true loss of all vortices under the same microwave force
and (ii) the sum of the values that an NV spin reads next to each vortex.
Output: data/neighbors.json
"""
import sys, json, glob
sys.path.insert(0, ".")
import numpy as np
from scipy.special import j0, j1
import params as P, physics as ph

lam, d, eta = P.LAMBDA_0_NM*1e-9, P.THICKNESS_NM*1e-9, P.ETA_V
fn, fr = P.F_NV_HZ, P.F_RES_HZ
k = np.linspace(1e3, 1.2e9, 240001); tau = np.sqrt(k**2+lam**-2)
Vk = P.PHI0**2/(P.MU0*lam**2)*(d/tau**2 + 2/(lam**2*tau**3*k*(tau+k/np.tanh(tau*d/2))))
C = ph.core_form(lam)(k)
def table(form2):
    """V'/r and V'' on a radial grid."""
    r = np.linspace(60e-9, 3.2e-6, 700); W = Vk*C*form2*k/(2*np.pi); a = []; b = []
    for x in r:
        q = k*x; J1 = j1(q)
        a.append(np.trapezoid(-W*k*J1, k)/x); b.append(np.trapezoid(-W*k**2*(j0(q)-J1/q), k))
    return r, np.array(a), np.array(b)
TV = table(C); TH = {D: table(ph.disk_form(D/2*1e-6)(k)) for D in (.15, .20)}
def hess(dx, dy, T):
    r = np.hypot(dx, dy); A = np.interp(r, T[0], T[1]); B = np.interp(r, T[0], T[2]); c, s = dx/r, dy/r
    return np.array([[B*c*c+A*s*s, (B-A)*c*s], [(B-A)*c*s, B*s*s+A*c*c]])
r0, a0, b0 = TV
chk = float(np.interp(3e-6, r0, a0)/(-P.PHI0**2/(np.pi*P.MU0)/3e-6**3))
res = {"far_field_check": chk, "pair_stiffness_500nm": float(np.interp(5e-7, r0, (a0+b0)/2)), "films": {}}
def analyse(v, H, q, D):
    v = np.asarray(v).reshape(-1, 2)*1e-6; H = np.asarray(H).reshape(-1, 2)*1e-6; n = len(v)
    K = np.zeros((2*n, 2*n))
    for i in range(n):
        for j in range(n):
            if i != j:
                h = hess(*(v[i]-v[j]), TV); K[2*i:2*i+2, 2*i:2*i+2] += h; K[2*i:2*i+2, 2*j:2*j+2] -= h
        for c, m in zip(H, q):
            if m: K[2*i:2*i+2, 2*i:2*i+2] += abs(m)*hess(*(v[i]-c), TH[D])
    M = lambda f: np.real(-2j*np.pi*f*np.linalg.inv(K-2j*np.pi*f*eta*np.eye(2*n)))*eta   # mobility / free
    def nv(f): m = np.diag(M(f)); return (m[0::2]+m[1::2])/2          # averaged over x, y as the NV sees it
    Mr = M(fr); out = []
    for ax in (0, 1):
        e = np.zeros(2*n); e[ax::2] = 1; true = e @ Mr @ e; out.append(nv(fn).sum()/true)
    # two lines: effective stiffness from the ratio, then extrapolate each vortex to fr
    f1, f2 = 2.52e9, 3.35e9; m1, m2 = nv(f1), nv(f2)
    fp2 = np.clip((m2-m1)/(m1/f1**2-m2/f2**2+1e-300), 0, None); g = m1*(1+fp2/f1**2); ext = g/(1+fp2/fr**2)
    two = []
    for ax in (0, 1):
        e = np.zeros(2*n); e[ax::2] = 1; two.append(ext.sum()/(e @ Mr @ e))
    stiff = [np.trace(K[2*i:2*i+2, 2*i:2*i+2])/2/(2*np.pi*eta)/1e9 for i in range(n)]
    return dict(n=n, Eq8_over_true=[float(min(out)), float(max(out))], two_lines_over_true=[float(min(two)), float(max(two))],
                neighbor_depinning_GHz=[float(min(stiff)), float(np.median(stiff)), float(max(stiff))],
                single_over_free=[float(nv(fn).min()), float(nv(fn).max())], min_eig=float(np.linalg.eigvalsh(K).min()/(2*np.pi*eta)/1e9))
for f in sorted(glob.glob("data/cooling_ramp/*.json")):
    j = json.load(open(f))
    if len(j["interstitial_um"]) < 1: continue
    res["films"][j["name"]] = analyse(j["interstitial_um"], j["hole_centers_um"], j["hole_quanta"], j["hole_diam_um"] or .15)
json.dump(res, open("data/neighbors.json", "w"), indent=1)
print(chk, res["pair_stiffness_500nm"])
for n_, v in res["films"].items(): print(n_, {a: np.round(b, 3).tolist() if not isinstance(b, int) else b for a, b in v.items()})
