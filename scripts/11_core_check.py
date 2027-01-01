"""Ginzburg-Landau check of the core form factor used for the stray field.
Solves the isolated bulk vortex (kappa = lambda/xi = 1) by relaxation and
compares the Fourier transform of B(r) with the Clem and London forms."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
from scipy.integrate import solve_bvp
from scipy.special import j0, k0, k1
import physics as ph
kap = 1.0
# lengths in xi, psi = f e^{i phi}, q = A_phi*... ; a(r) = A_phi r (flux units -> 1)
def rhs(r, y):
    f, fp, a, ap = y                         # Q = (1-a)/r
    return np.array([fp, -fp/r + f*((1-a)/r)**2 - f*(1-f*f), ap, ap/r - f*f*(1-a)/kap**2])
def bc(l, u):
    return np.array([l[0]-l[1]*1e-3, l[2]-l[3]*0.5e-3, u[0]-1, u[2]-1])
r = np.linspace(1e-3, 14, 3000)
y = np.array([np.tanh(r/1.5), 1/1.5/np.cosh(r/1.5)**2, 1-np.exp(-r*r/4), r/2*np.exp(-r*r/4)])
s = solve_bvp(rhs, bc, r, y, tol=1e-7, max_nodes=200000)
f, fp, a, ap = s.sol(r); b = ap/r            # B/Bc2
flux = np.trapezoid(b*r, r)                  # should be 1 (Phi0/2pi units)
k = np.array([.5, 1, 1.5, 2, 2.5, 3])        # 1/xi
gl = np.array([np.trapezoid(b*r*j0(q*r), r) for q in k])/flux
lon = 1/(1+k**2*kap**2)
cl = lon*ph.core_form(50e-9, 50e-9)(k/50e-9)
print("converged", s.status, "flux", flux, "b(0)", b[0])
for q in zip(k, gl, lon, cl): print("k xi=%.1f  GL %.4f  London %.4f  Clem %.4f" % q)
json.dump(dict(k_xi=k.tolist(), GL=gl.tolist(), London=lon.tolist(), Clem=cl.tolist(), flux=float(flux), b0=float(b[0])), open("data/core_check.json", "w"), indent=1)
