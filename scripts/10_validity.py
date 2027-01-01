"""How far can the loss meter be trusted? One function per question.
A frequency conversion and its model-free bounds      E pinning needed to cut loss
B Zeeman shift and state mixing of the NV spin        F change of drag and mobility on cooling
C finite vortex core (Clem model)                     G current distribution of a CPW
D noise allowed by the TDGL bound for hole-held flux  H size of the resonator signal
Output: data/validity.json, data/validity.npz
"""
import sys, json
sys.path.insert(0, ".")
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipk, i0e, i1e
import params as P, physics as ph

lam, d, h, T = P.LAMBDA_0_NM*1e-9, P.THICKNESS_NM*1e-9, P.NV_HEIGHT_NM*1e-9, P.T_MEAS_K
eta, g = P.ETA_V, P.GAMMA_E
fnv, fr = P.F_NV_HZ, P.F_RES_HZ
n = ph.nv_axis(P.NV_THETA_DEG, 0.)
out, arr = {}, {}

# ---------------------------------------------------------------- A
ratio = lambda fp, f: (1+(fp/f)**2)/(1+(fp/fnv)**2)     # meter / true loss
A = {"fp_GHz": [0.1, 0.25, 0.5, 1, 2, 2.87, 5, 10]}
for f in (3e9, 4e9, 5e9, 6e9, 8e9):
    A[f"{f/1e9:.0f}GHz"] = [ratio(x*1e9, f) for x in A["fp_GHz"]]
    A[f"{f/1e9:.0f}GHz_worst"] = (fnv/f)**2
    fl = lambda x, e: ratio(x, f) - (1-e)
    A[f"{f/1e9:.0f}GHz_fp_for_5pct"] = brentq(lambda x: fl(x, .05), 1e6, 1e11) if (fnv/f)**2 < .95 else None
    A[f"{f/1e9:.0f}GHz_fp_for_10pct"] = brentq(lambda x: fl(x, .10), 1e6, 1e11) if (fnv/f)**2 < .90 else None
out["A"] = A
arr["A_fp"] = np.logspace(7.5, 11, 200)

# ---------------------------------------------------------------- B
FR = ph.nv_frame(P.NV_THETA_DEG)
xs = np.linspace(-200e-9, 200e-9, 81)
X, Y = np.meshgrid(xs, xs, indexing="ij")
B0, G0 = ph.field_and_gradient_maps(X, Y, h, lam, d)
gp, _ = ph.geometric_factors(G0, n)
base = 3*g**2/4*ph.Sx_harmonic(2*np.pi*fnv, T, eta, 0)*gp
B = {}
for bias in (0., 8.27e-3, 12.4e-3):                # uniform extra field along z
    Bt = B0 + np.array([0, 0, bias])[:, None, None]
    r1, r2, f1, f2 = ph.nv_line_rates(Bt, G0, T, eta, 0., FR)
    full = 1.5*(r1+r2)
    shift = base*fnv**2*0.5*(1/f1**2+1/f2**2)      # Eq. (4) at the two measured lines
    halo = base > 0.1*base.max()
    q = lambda a: [float(a[halo].min()), float(np.median(a[halo])), float(a[halo].max())]
    ic = np.unravel_index(np.argmax(full), full.shape)
    B[f"bias_{bias*1e3:.1f}mT"] = dict(peak_eq4=float(base.max()), peak_full=float(full.max()),
        full_over_eq4=q(full/base), full_over_shifted=q(full/shift), line_low_GHz=q(f1/1e9),
        line_high_GHz=q(f2/1e9), lines_at_peak_GHz=[float(f1[ic]/1e9), float(f2[ic]/1e9)])
    if bias == 0:
        arr.update(B_x=xs, B_base=base, B_full=full, B_f1=f1, B_f2=f2)
        bp = np.einsum("i,i...->...", n, B0); B["Bpar_max_mT"] = float(bp.max()*1e3)
        B["Btrans_max_mT"] = float(np.sqrt((B0**2).sum(0)-bp**2).max()*1e3)
out["B"] = B

# ---------------------------------------------------------------- C
xi_v = ph.clem_core_radius
t = T/P.TC_K
b_tf, b_q = (1-t**2)/(1+t**2), 1-t**2
C = {"clem_check_kappa0.707": xi_v(0.7071), "clem_check_kappa50": xi_v(50.),
     "Bc2_2K_over_0K": [b_tf, b_q]}
gmax = {}
for nm, xi in (("xi0", 49.9e-9), ("xi2K_lo", 49.9e-9/np.sqrt(b_q)), ("xi2K_hi", 49.9e-9/np.sqrt(b_tf))):
    xv = xi_v(lam/xi)*xi
    C[nm] = dict(xi_nm=xi*1e9, xi_v_nm=xv*1e9)
    for hh in (20e-9, 35e-9, 50e-9, 75e-9, 100e-9, 150e-9):
        r = []
        for ff in (ph.point, ph.core_form(lam, xi)):
            Bq, Gq = ph.field_and_gradient_maps(X, Y, hh, lam, d, ff)
            r += [ph.geometric_factors(Gq, n)[0].max(), np.max(np.einsum("i,i...->...", n, Bq)), Bq[2].max()]
        C[nm][f"h{hh*1e9:.0f}"] = dict(gperp_ratio=r[3]/r[0], Bpar_ratio=r[4]/r[1], Bz_mT=[r[2]*1e3, r[5]*1e3])
out["C"] = C
hh_ = np.linspace(20e-9, 150e-9, 27); cc = []
xi = 49.9e-9
for hh in hh_:
    cc.append([ph.geometric_factors(ph.field_and_gradient_maps(X, Y, hh, lam, d, ff)[1], n)[0].max() for ff in (ph.point, ph.core_form(lam, xi))])
pre = 3*g**2/4*ph.Sx_harmonic(2*np.pi*fnv, T, eta, 0)
arr["C_h"] = hh_; arr["C_rate"] = np.array(cc)*pre
# peak rate at 50 nm: table values of xi and drag, and both taken at 2 K
c2 = lambda q: pre/q*ph.geometric_factors(ph.field_and_gradient_maps(X, Y, h, lam, d, ph.core_form(lam, 49.9e-9/np.sqrt(q)))[1], n)[0].max()
out["C"]["peak_rate_50nm"] = dict(no_core=cc[6][0]*pre, core=cc[6][1]*pre, core_drag_2K=[c2(b_q), c2(b_tf)])
# Ginzburg-Landau form factor (scripts/11_core_check.py) instead of the Clem form
cg = json.load(open("data/core_check.json"))
kk = np.r_[0, np.array(cg["k_xi"])]/49.9e-9; rt = np.r_[1, np.array(cg["GL"])/np.array(cg["London"])]
gl = lambda k: np.exp(np.interp(k, kk, np.log(rt), right=np.nan)) if np.ndim(k) == 0 else np.exp(np.where(k <= kk[-1], np.interp(k, kk, np.log(rt)), np.log(rt[-1])+(k-kk[-1])*(np.log(rt[-1]/rt[-2])/(kk[-1]-kk[-2]))))
out["C"]["peak_rate_50nm"]["GL_core"] = pre*ph.geometric_factors(ph.field_and_gradient_maps(X, Y, h, lam, d, gl)[1], n)[0].max()

# ---------------------------------------------------------------- D
share = 0.086                    # TDGL upper bound, scripts/02_tdgl_ac_loss.py
D = {"share": share}
for dia in (150e-9, 200e-9):
    _, Gh = ph.field_and_gradient_maps(X, Y, h, lam, d, ph.disk_form(dia/2))
    gh = ph.geometric_factors(Gh, n)[0].max()
    vis = share*pre*gh                     # upper bound: viscous-like, flat in f
    D[f"{dia*1e9:.0f}"] = dict(gperp_ratio=gh/gp.max(), bound_rate=vis,
        bound_rate_w2=vis*(fnv/fr)**2, interstitial_over_bound=base.max()/vis)
    arr[f"D_gh{dia*1e9:.0f}"] = ph.geometric_factors(Gh, n)[0]
out["D"] = D

# ---------------------------------------------------------------- E
E = {}
for f in (4e9, 5e9, 6e9, 8e9):
    k = 2*np.pi*f*eta
    E[f"{f/1e9:.0f}GHz"] = dict(half=k, factor10=3*k, factor100=np.sqrt(99)*k)
Bc = P.PHI0/(2*np.sqrt(2)*np.pi*lam*49.9e-9)
U = Bc**2/(2*P.MU0)*np.pi*(49.9e-9)**2*d
E.update(Bc_mT=Bc*1e3, U_core_K=U/P.KB, kp_core_max=2*U/(49.9e-9)**2,
         fp_core_max_GHz=2*U/(49.9e-9)**2/(2*np.pi*eta)/1e9)
E["fraction_of_core_pinning_for_half"] = E["5GHz"]["half"]/E["kp_core_max"]
F1 = P.PHI0*np.sqrt(8*fr*P.HBAR*2*np.pi*fr/50.)*(2/np.pi)/10e-6   # one photon, centre
E["single_photon_force_N"] = F1; E["displacement_at_half_m"] = F1/E["5GHz"]["half"]/np.sqrt(2)
out["E"] = E

# ---------------------------------------------------------------- F
crp = lambda U, T: 1/(i0e(U/2/T)*np.exp(U/2/T))**2      # dc mobility/free mobility
F = {"drag_ratio_0K_over_2K": [1/b_tf, 1/b_q], "Tact": P.T_ACT_K,
     "mobility_vs_T": {str(x): crp(P.T_ACT_K, x) for x in (0.02, 0.05, .1, .2, .3, .5, 1, 2, 4)},
     "mobility_2K_range": {str(u): crp(u, 2.) for u in (0.29, 0.37, 0.57, 4.2)}}
# Coffey-Clem: real mobility * eta at frequency f for barrier U (K) and pin stiffness kp
def cc_mob(f, U, TT, kp):
    nu = U/2/TT; r = i1e(nu)/i0e(nu); I02 = (i0e(nu)*np.exp(nu))**2
    tau = eta/kp*(I02-1)/(I02*r)
    w = 2*np.pi*f*tau
    return (1/I02+w**2)/(1+w**2)
F["CC_bounds_check"] = [float(np.min([cc_mob(5e9,u,tt,k)/cc_mob(2.87e9,u,tt,k) for u in (.1,.37,2,10) for tt in (.05,.2,1,2) for k in np.logspace(-9,-1,60)])),
                        float(np.max([cc_mob(5e9,u,tt,k)/cc_mob(2.87e9,u,tt,k) for u in (.1,.37,2,10) for tt in (.05,.2,1,2) for k in np.logspace(-9,-1,60)]))]
# period a of a sinusoidal pin of depth U that gives f_p = 5 GHz: k = 2 pi^2 U/a^2
F["period_for_fp_5GHz_nm"] = float(np.sqrt(2*np.pi**2*P.KB*P.T_ACT_K/E["5GHz"]["half"])*1e9)
arr["F_T"] = np.linspace(.02, 2.5, 200); arr["F_mob"] = crp(P.T_ACT_K, arr["F_T"])
# loss at 5 GHz after a change of the drag by a factor e, relative to 2 K
lo = lambda e, f: e/((f/5)**2+e**2)
F["loss_after_drag_change"] = {str(e): {str(f): lo(e, f)/lo(1, f) for f in (0, 1, 5, 15)} for e in (.67, 1.26, 1.52, 2, 3)}
out["F"] = F

# ---------------------------------------------------------------- G
def cpw(wc=10., gap=6., wg=200., leff=0.055, nmin=.01, leak=True):
    """Sheet current of a symmetric CPW (um) from the London equation of thin
    strips, mu0 leff K + A[K] = const on each conductor, total current zero."""
    def mesh(a, b):
        L = b-a; x = [0.]; s = nmin
        while x[-1] < L/2:
            x.append(x[-1]+s); s = min(s*1.08, L/40)
        x = np.array(x)*(L/2)/x[-1]
        return np.r_[a+x, (b-x[::-1])[1:]]
    a = wc/2; b = a+gap
    e1_, e2_, e3_ = mesh(-b-wg, -b), mesh(-a, a), mesh(b, b+wg)
    lo = np.r_[e1_[:-1], e2_[:-1], e3_[:-1]]; hi = np.r_[e1_[1:], e2_[1:], e3_[1:]]
    c = (lo+hi)/2; w = hi-lo; id_ = np.r_[0*e1_[1:], 0*e2_[1:]+1, 0*e3_[1:]+2].astype(int)
    N = len(c)
    F_ = lambda u: u*np.log(np.maximum(abs(u), 1e-30))-u
    A = -(F_(hi[None]-c[:, None])-F_(lo[None]-c[:, None]))/(2*np.pi)   # /mu0
    M = np.zeros((N+2, N+2)); r = np.zeros(N+2)
    M[:N, :N] = A+np.diag(np.full(N, leff))
    M[:N, N][id_ == 1] = -1; M[:N, N+1][id_ != 1] = -1
    M[N, :N][id_ == 1] = w[id_ == 1]; r[N] = 1
    M[N+1, :N][id_ != 1] = w[id_ != 1]; r[N+1] = -1
    K = np.linalg.solve(M, r)[:N]
    return c, K*wc, id_, w
c, K, id_, w = cpw()
G = {"check_total": float(np.sum(K[id_ == 1]*w[id_ == 1])/10)}
k_ = 5/11.; conf = lambda y: (10/(2*ellipk(k_**2)))*11/np.sqrt(abs((25-y**2)*(121-y**2)))
iso = lambda y: (2/np.pi)/np.sqrt(1-(2*y/10)**2)
pts = [0., 2.5, 4., 4.8]
G["centre_strip"] = {str(y): dict(isolated=float(iso(y)), cpw_analytic=float(conf(y)), cpw_london=float(np.interp(y, c[id_ == 1], K[id_ == 1]))) for y in pts}
for wg in (20., 50., 200., 1000.):
    c2, K2, i2, w2 = cpw(wg=wg)
    G[f"ground_width_{wg:.0f}"] = {str(y): float(np.interp(y, c2[i2 == 1], K2[i2 == 1])) for y in pts}
    G[f"ground_width_{wg:.0f}"]["ground"] = {str(y): float(abs(np.interp(11+y, c2[i2 == 2], K2[i2 == 2]))) for y in (0.2, 1., 5., 10.)}
c3, K3, i3, w3 = cpw(leff=.0167); G["centre_strip_leff17"] = {str(y): float(np.interp(y, c3[i3 == 1], K3[i3 == 1])) for y in pts}
c3, K3, i3, w3 = cpw(leff=.11); G["centre_strip_leff110"] = {str(y): float(np.interp(y, c3[i3 == 1], K3[i3 == 1])) for y in pts}
arr.update(G_y=c, G_K=abs(K), G_id=id_)
g2 = float(np.sum(K[id_ == 1]**2*w[id_ == 1])/10); g2g = float(np.sum(K[id_ != 1]**2*w[id_ != 1])/10)
G["mean_g2_centre"] = g2; G["int_g2_ground_over_w"] = g2g
out["G"] = G

# ---------------------------------------------------------------- H
q1 = ph.per_vortex_inverse_Q(2*np.pi*fr, eta, 0, 1, 1, 10e-6, 50.)   # g = s = 1
leng = 299792458/np.sqrt(5.5)/(2*fr)
H = {"length_mm": leng*1e3, "invQ_g1": q1}
for Bt in (0.1e-3, 1e-3):
    N = Bt/P.PHI0*10e-6*leng
    H[f"{Bt*1e3}mT"] = dict(N_centre=N, invQ=N*q1*g2*.5)
s1, s2_ = ph.mattis_bardeen(2., P.TC_K, fr)
H["sigma1_over_sigma2_5GHz_2K"] = s1/s2_
out["H"] = H
json.dump(out, open("data/validity.json", "w"), indent=1, default=float)
np.savez("data/validity.npz", **arr)
print(json.dumps(out, indent=1, default=float))
