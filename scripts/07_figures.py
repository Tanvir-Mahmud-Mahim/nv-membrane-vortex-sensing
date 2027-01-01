"""All figures of the article and the supplementary material.

Usage: python scripts/07_figures.py [name ...]     (output folder: $FIG_DIR)
Main: idea, vortex, maps, tests, trust.  Supplementary: s1 .. s4.
Figures are drawn at their printed width (6.5 in); no text is below 7.5 pt.
"""
import sys, json, glob, os
sys.path.insert(0, ".")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
from figstyle import C
import params as P
import physics as ph

OUT = os.environ.get("FIG_DIR", "figures")
os.makedirs(OUT, exist_ok=True)
W = 6.5
lam, d, h = P.LAMBDA_0_NM * 1e-9, P.THICKNESS_NM * 1e-9, P.NV_HEIGHT_NM * 1e-9
n_nv = ph.nv_axis(P.NV_THETA_DEG, P.NV_PHI_DEG)
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.8,
                     "savefig.bbox": None, "lines.linewidth": 1.5})
L = lambda f: json.load(open(f"data/{f}.json"))


def lab(ax, s, dx=-0.02, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="right")


def save(fig, name):
    for e in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=300)
    plt.close(fig); print("saved", name)


def ticks(ax, v, which="x"):
    a = getattr(ax, which + "axis")
    a.set_major_locator(FixedLocator(v)); a.set_major_formatter(FixedFormatter([f"{q:g}" for q in v]))
    a.set_minor_locator(NullLocator())


# ------------------------------------------------------------------ Fig. 1
def fig_idea():
    m = np.load("data/nv_maps_anti15_r1.5.npz")
    fig = plt.figure(figsize=(W, 2.55))
    ax = fig.add_axes([0.0, 0.0, 0.40, 1.0]); ax.set_xlim(0, 10); ax.set_ylim(0, 9.8); ax.axis("off")
    y, hh = 1.5, 1.5
    ax.add_patch(mpatches.Rectangle((0.3, y), 9.4, hh, fc="#c3ccd5", ec="#5b6b7a", lw=0.8))
    ax.add_patch(mpatches.Rectangle((1.9, y), 1.1, hh, fc="white", ec="#5b6b7a", lw=0.8))
    ax.add_patch(mpatches.Rectangle((0.3, 4.6), 9.4, 0.95, fc="#e4f1e7", ec="#3c7a4d", lw=0.8))
    ax.text(5, 0.75, "superconducting tantalum film", ha="center", va="center")
    ax.text(5.0, 5.07, "diamond", ha="center", va="center", color="#2d5f3b")
    t = np.linspace(0, 1, 40)
    for x0, c in ((2.45, C["orange"]), (7.5, C["blue"])):
        for s in (-.22, 0, .22):
            ax.plot(x0 + s * (1 + 2.2 * t**2), y - .25 + 3.1 * t, color=c, lw=1.2)
        ax.plot(x0, 4.95, "o", ms=5.5, color=C["verm"], zorder=5)
        ax.annotate("", xy=(x0 + .55, 5.85), xytext=(x0, 4.95), zorder=6,
                    arrowprops=dict(arrowstyle="->", color=C["verm"], lw=1.3))
    ax.add_patch(mpatches.Ellipse((7.5, y + hh / 2), .55, hh * .95, fc=C["blue"], ec="none"))
    for s in (1, -1):
        ax.annotate("", xy=(7.5 + 1.25 * s, y + hh / 2), xytext=(7.5 + .35 * s, y + hh / 2),
                    arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
    ax.text(2.45, 7.9, "flux in a hole:\nno core, quiet", ha="center", va="center", color="#a86f00")
    ax.text(7.5, 7.9, "vortex between holes:\nmoving core, noisy", ha="center", va="center", color=C["blue"])
    ax.text(5.0, 6.35, "NV spins", ha="center", va="center", color=C["verm"])
    x = m["x"] * 1e6; ext = [x[0], x[-1], x[0], x[-1]]
    for i, (k, tt) in enumerate((("Bpar", "magnetic field"), ("rate", "spin relaxation rate"))):
        a = fig.add_axes([0.415 + 0.205 * i, 0.20, 0.19, 0.19 * W / 2.55])
        if k == "Bpar":
            lim = abs(m[k]).max(); a.imshow(m[k], extent=ext, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        else:
            a.imshow(m[k], extent=ext, origin="lower", cmap="magma", norm=LogNorm(1e3, 5e4))
        for hx, hy in m["holes"]:
            a.add_patch(plt.Circle((hx, hy), .075, fill=False, ec="k" if i == 0 else "w", lw=.5))
        a.set_xticks([]); a.set_yticks([]); a.set_title(tt, pad=4)
    fig.text(0.512, 0.10, "shows all flux", ha="center", va="center")
    fig.text(0.717, 0.10, "shows lossy flux", ha="center", va="center")
    a = fig.add_axes([0.825, 0, 0.175, 1]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    for yy, s, fc in ((.70, "measured\nnoise", "#fde7d9"), (.20, "microwave loss\nof this vortex", "#dbe9f6")):
        a.add_patch(mpatches.FancyBboxPatch((.05, yy), .9, .19, boxstyle="round,pad=0.01,rounding_size=0.04",
                                            fc=fc, ec="#444", lw=.8))
        a.text(.5, yy + .095, s, ha="center", va="center")
    a.annotate("", xy=(.18, .41), xytext=(.18, .69), arrowprops=dict(arrowstyle="->", lw=1.4))
    a.text(.26, .55, "fluctuation-\ndissipation\ntheorem", ha="left", va="center")
    save(fig, "fig_idea")


# ------------------------------------------------------------------ Fig. 2
def fig_vortex():
    o = L("observables"); mp = np.load("data/observables_maps.npz")
    fig = plt.figure(figsize=(W, 2.35))
    ax = fig.add_axes([.07, .19, .255, .70]); r = np.linspace(0, 400e-9, 401)
    B = lambda f: ph.vortex_radial(r, h, lam, d, f)[0] * 1e3
    ax.plot(r * 1e9, B(None), color=C["blue"], label="vortex")
    ax.plot(r * 1e9, B(ph.disk_form(75e-9)), "--", color=C["orange"], label="flux in\n150 nm hole")
    ax.set_xlabel("distance from center (nm)"); ax.set_ylabel("magnetic field (mT)")
    ax.set_xlim(0, 400); ax.set_ylim(0, 24); ax.legend(loc="upper right"); lab(ax, "(a)")
    x = mp["x"] * 1e9; h_ = .70; w_ = h_ * 2.35 / W
    ax = fig.add_axes([.405, .19, w_, h_])
    R = 3 * P.GAMMA_E**2 / 4 * ph.Sx_harmonic(2 * np.pi * P.F_NV_HZ, P.T_MEAS_K, P.ETA_V, 1e-6) * mp["gperp"]
    im = ax.imshow(R / 1e3, extent=[x[0], x[-1]] * 2, origin="lower", cmap="magma", vmin=0, vmax=46)
    ax.set_xlim(-250, 250); ax.set_ylim(-250, 250); ticks(ax, [-200, 0, 200]); ticks(ax, [-200, 0, 200], "y")
    ax.set_xlabel("x (nm)"); ax.set_ylabel("y (nm)", labelpad=-2); ax.set_title("added NV rate (1000/s)", pad=4)
    cb = fig.colorbar(im, cax=fig.add_axes([.405 + w_ + .01, .19, .012, h_])); cb.set_ticks([0, 20, 40]); lab(ax, "(b)")
    ax = fig.add_axes([.785, .19, .205, .70]); s = o["sensitivity"]
    a = np.array(s["h_nm"]); b = np.array(s["h_nm_no_core"])
    ax.loglog(b[:, 0], b[:, 1], "s--", color=C["grey"], ms=3.5, label="core ignored")
    ax.loglog(a[:, 0], a[:, 1], "o-", color=C["blue"], ms=4, label="with core")
    ax.axhline(1e3, color="k", ls=":", lw=1); ax.text(19.5, 820, "NV without vortex", va="top", fontsize=7.8)
    ticks(ax, [20, 50, 100]); ax.set_xlim(18, 168); ax.set_ylim(3e2, 1e7)
    ax.set_xlabel("NV height (nm)"); ax.set_ylabel("peak NV rate (1/s)", labelpad=1)
    ax.legend(loc="upper right", borderaxespad=.2); lab(ax, "(c)")
    save(fig, "fig_vortex")


# ------------------------------------------------------------------ Fig. 3
def psi_panel(ax, npz, holes, D, inter, q, title, key=None):
    z = np.load(npz); s = z["sites_um"] if "sites_um" in z else z["sites"]
    ax.tripcolor(s[:, 0], s[:, 1], z["elements"], abs(z["psi"]), cmap="viridis", vmin=0, vmax=1,
                 shading="gouraud", rasterized=True)
    for (hx, hy), n in zip(holes, q):
        ax.add_patch(plt.Circle((hx, hy), D / 2, fc="white", ec="k", lw=.5))
        if n: ax.text(hx, hy, str(n), ha="center", va="center", fontsize=7.5)
    v = np.asarray(inter).reshape(-1, 2)
    ax.plot(v[:, 0], v[:, 1], "o", mfc="none", mec=C["orange"], ms=8, mew=1.5)
    ax.set_xlim(s[:, 0].min(), s[:, 0].max()); ax.set_ylim(s[:, 1].min(), s[:, 1].max())
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, pad=4)


def ramp_counts(**kw):
    out = []
    for f in sorted(glob.glob("data/cooling_ramp/*.json")):
        j = json.load(open(f))
        if all(j[k] == v for k, v in kw.items()): out.append(len(j["interstitial_um"]))
    return out


def scr_counts(name, r, Lam):
    return [len(q["inter"]) for q in L("screening") if q["name"] == name and q["r"] == r and q["Lam_nm"] == Lam]


def fig_maps():
    cz = L("fieldcool_sweep/anti15_r1.5"); m = np.load("data/nv_maps_anti15_r1.5.npz"); S = L("nv_maps")
    fig = plt.figure(figsize=(W, 4.85))
    x = m["x"] * 1e6; ext = [x[0], x[-1], x[0], x[-1]]; w = .275; hh = w * W / 4.85; y = .565
    ax = fig.add_axes([.025, y, w, hh])
    psi_panel(ax, "data/fieldcool_sweep/anti15_r1.5.npz", cz["hole_centers_um"], .15,
              cz["interstitial_um"], cz["hole_quanta"], "trapped flux (simulated)"); lab(ax, "(a)", .03)
    for i, (k, tt, cl) in enumerate((("Bpar", "field along NV axis", "mT"), ("rate", "NV relaxation rate", "1/s"))):
        ax = fig.add_axes([.36 + .335 * i, y, w, hh])
        if i == 0:
            z = m[k] * 1e3; lim = abs(z).max(); im = ax.imshow(z, extent=ext, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        else:
            im = ax.imshow(m[k], extent=ext, origin="lower", cmap="magma", norm=LogNorm(1e3, 5e4))
        for hx, hy in m["holes"]:
            ax.add_patch(plt.Circle((hx, hy), .075, fill=False, ec="w" if i else "k", lw=.6))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(tt, pad=4); lab(ax, "(b)" if i == 0 else "(c)", .03)
        ca = fig.add_axes([.36 + .335 * i, y - .035, w, .018]); cb = fig.colorbar(im, cax=ca, orientation="horizontal")
        ca.text(1.02, .5, cl, transform=ca.transAxes, va="center", fontsize=8)
    ax = fig.add_axes([.085, .09, .36, .345])
    for pre, c, mk, l in (("bare", C["verm"], "^", "no holes"), ("anti15", C["blue"], "o", "150 nm holes"),
                          ("anti20", C["green"], "s", "200 nm holes")):
        ks = [k for k in S if k.startswith(pre + "_r") and k.count("_") == 1]
        ks.sort(key=lambda k: S[k]["B_over_Bphi"])
        ax.plot([S[k]["B_over_Bphi"] for k in ks], [S[k]["n_interstitial"] for k in ks], mk + "-", color=c, ms=4.5, label=l)
    ax.set_xlabel("cooling field / matching field"); ax.set_ylabel("vortices between holes")
    ax.set_ylim(-1, 30); ax.legend(loc="upper left"); lab(ax, "(d)")
    ax = fig.add_axes([.66, .09, .325, .345])
    rows = [("field pulse, strong", [S["anti15_r1.5"]["n_interstitial"]]), ("field pulse, weak", [S["anti15_r1.5_seed20"]["n_interstitial"]]),
            ("slow cooling", ramp_counts(geom="anti15", B_over_Bphi=1.5, L_um=2.0)),
            ("slow cooling,\nscreening included", scr_counts("150 nm holes", 1.5, 110.) + scr_counts("150 nm holes", 1.5, 33.))]
    for i, (l, v) in enumerate(rows):
        u, c_ = np.unique(v, return_counts=True)
        ax.scatter(u, [-i] * len(u), s=22 + 13 * (c_ - 1), color=C["blue"] if i > 1 else C["grey"], zorder=3)
    ax.axvline(S["bare_r1.5"]["n_interstitial"], color=C["verm"], ls="--", lw=1.2)
    ax.text(18.3, -2.5, "no holes", color=C["verm"], rotation=90, ha="right", va="center")
    ax.set_yticks([0, -1, -2, -3]); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-3.5, .5); ax.set_xlim(0, 21)
    ax.set_xlabel("vortices between holes"); ax.grid(axis="y", lw=.4, color="#ccc"); ax.tick_params(axis="y", length=0)
    lab(ax, "(e)")
    save(fig, "fig_maps")


# ------------------------------------------------------------------ Fig. 4
def fig_tests():
    R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob("data/ac_loss/*.json")}
    q = L("langevin_checks"); fig = plt.figure(figsize=(W, 2.45))
    ax = fig.add_axes([.07, .19, .29, .70])
    Pf = (P.PHI0 * 1e-3 / (P.FILM_W * 1e-6))**2 / (2 * P.ETA_V) * 1e12; g = lambda c: R[c + "_I1000"]["P_W"] * 1e12
    v = [(g("anti15_B8") - g("anti15_B0")) / 8, (g("anti15_B12") - g("anti15_B8")) / 4, (g("bare_B4") - g("bare_B0")) / 3]
    ax.bar(range(3), v, color=[C["orange"], C["blue"], C["blue"]], width=.58)
    for i, u in enumerate(v): ax.text(i, u + 4, f"{u:.0f}", ha="center")
    ax.axhline(Pf, color=C["verm"], ls="--", lw=1.3)
    ax.set_xticks(range(3)); ax.set_xticklabels(["flux in\na hole", "vortex\nbetween\nholes", "vortex,\nno holes"])
    ax.set_ylabel("power per flux quantum (pW)"); ax.set_ylim(0, 145); ax.set_xlim(-.5, 2.5); ax.tick_params(axis="x", length=0); lab(ax, "(a)")
    ax = fig.add_axes([.455, .19, .22, .70])
    for k, c, mk, l in (("harmonic", C["blue"], "o", "smooth well"), ("double_well", C["verm"], "s", "hopping")):
        a = q["fdt"][k]; ax.loglog(a["w"], a["P_fdt"], color=c); ax.loglog(a["w"], a["P_drive"], mk, color=c, mfc="none", ms=4.5, label=l)
    ax.set_xlabel("drive frequency (model units)"); ax.set_ylabel("absorbed power (model units)", labelpad=1)
    ax.set_xlim(5e-3, 40); ax.set_xticks([1e-2, 1, 10]); ax.set_ylim(1e-5, 1); ax.legend(loc="upper left", handletextpad=.2); lab(ax, "(b)")
    ax = fig.add_axes([.77, .19, .22, .70])
    for u, c in zip(q["echo"][1:], (C["blue"], C["orange"], C["verm"])):
        t = np.array(u["t"]); ax.plot(t / t[-1], u["coh_sim"], color=c, lw=2.2); ax.plot(t / t[-1], u["coh_eq5"], "--", color="k", lw=1)
    ax.plot([], [], color=C["grey"], lw=2.2, label="simulation"); ax.plot([], [], "--", color="k", lw=1, label="Eq. (5)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.3); ax.set_yticks([0, .5, 1]); ticks(ax, [0, .5, 1]); ax.legend(loc="upper right", borderaxespad=.2)
    ax.set_xlabel("time (relative)"); ax.set_ylabel("echo signal", labelpad=1); lab(ax, "(c)")
    save(fig, "fig_tests")


# ------------------------------------------------------------------ Fig. 5
def fig_trust():
    fn = P.F_NV_HZ; fig = plt.figure(figsize=(W, 2.5))
    g = fig.add_gridspec(1, 3, left=.08, right=.985, top=.9, bottom=.18, wspace=.42)
    ax = fig.add_subplot(g[0]); fp = np.logspace(8, 10.7, 200)
    for f, c, s in ((4e9, C["green"], "-"), (5e9, C["blue"], "--"), (8e9, C["verm"], ":")):
        ax.semilogx(fp / 1e9, (1 + (fp / f)**2) / (1 + (fp / fn)**2), s, color=c, label=f"{f/1e9:.0f} GHz")
    ax.axhline(1, color="k", lw=.7); ax.set_ylim(0, 1.08); ax.set_xlim(.1, 50); ticks(ax, [.1, 1, 10])
    ax.legend(loc="lower left", title="resonator", handlelength=1.8)
    ax.set_xlabel("depinning frequency (GHz)"); ax.set_ylabel("Eq. (8) / true loss"); lab(ax, "(a)")
    ax = fig.add_subplot(g[1]); I = L("inference")
    for k, c, mk, l, sh in (("simple", C["grey"], "s", "one rate, Eq. (8)", 1 / 1.13), ("lines", C["blue"], "o", "two lines", 1.13)):
        r = I[k]; x = np.array([u["kp_true"] for u in r]) / (2 * np.pi * P.ETA_V) / 1e9
        m = np.array([np.array(u["invQ"]) / u["invQ_true"] for u in r])
        ax.errorbar(x * sh, m[:, 1], yerr=[m[:, 1] - m[:, 0], m[:, 2] - m[:, 1]], fmt=mk, color=c, ms=4.5, capsize=2.5, label="two NV lines" if k == "lines" else "total rate")
    ax.set_xscale("log"); ax.axhline(1, color="k", lw=.7); ax.set_ylim(0, 1.3); ticks(ax, [1e-4, 1e-2, 1]); ax.set_xticklabels(["$10^{-4}$", "$10^{-2}$", "1"])
    ax.legend(loc="lower left", handletextpad=.3); ax.set_xlabel("depinning frequency (GHz)"); ax.set_ylabel("recovered / true loss"); lab(ax, "(b)")
    ax = fig.add_subplot(g[2]); T = np.logspace(-2, np.log10(4), 200)
    from scipy.special import i0e
    mob = lambda U: (1 / (i0e(U / 2 / T) * np.exp(np.minimum(U / 2 / T, 300)))**2)
    for U, c, s in ((.1, C["green"], ":"), (.37, C["blue"], "-"), (1., C["orange"], "--")):
        ax.semilogx(T, mob(U), s, color=c, label=f"{U:g} K")
    ax.axvline(2, 0, .72, color=C["verm"], lw=1, ls="-."); ax.text(1.8, .12, "NV test", color=C["verm"], rotation=90, ha="right", va="bottom")
    ax.set_ylim(0, 1.5); ax.set_yticks([0, .5, 1]); ax.set_xlim(.01, 4); ticks(ax, [.01, .1, 1])
    ax.legend(loc="upper left", title="barrier height", handlelength=1.3, ncol=3, columnspacing=.5, handletextpad=.3, borderaxespad=.2)
    ax.set_xlabel("temperature (K)"); ax.set_ylabel("vortex mobility (relative)"); lab(ax, "(c)")
    save(fig, "fig_trust")


# ------------------------------------------------------------- supplementary
def fig_s4():
    from matplotlib.tri import Triangulation
    fig, A = plt.subplots(2, 4, figsize=(W, 3.75)); z = np.load("data/screening_maps.npz"); J = L("screening")
    x = z["x_um"]; e = [x[0], x[-1], x[0], x[-1]]
    for i, (nm, geom, D) in enumerate((("150 nm holes", "anti15", .15), ("no holes", "bare", 0))):
        cz = L(f"fieldcool_sweep/{geom}_r1.5")
        psi_panel(A[i, 0], f"data/fieldcool_sweep/{geom}_r1.5.npz", cz["hole_centers_um"], D, cz["interstitial_um"], cz["hole_quanta"], f"field pulse: {len(cz['interstitial_um'])}")
        j = json.load(open(f"data/cooling_ramp/{geom}_r1.5_t400_s1.json"))
        psi_panel(A[i, 1], f"data/cooling_ramp/{geom}_r1.5_t400_s1.npz", j["hole_centers_um"], D, j["interstitial_um"], np.abs(j["hole_quanta"]), f"cooling: {len(j['interstitial_um'])}")
        for k, (Lm, t) in enumerate(((None, "cooling, code 2"), (110., "with screening"))):
            ax = A[i, 2 + k]; q = [u for u in J if u["name"] == nm and u["r"] == 1.5 and u["Lam_nm"] == Lm and u["seed"] == 1][0]
            p = z[f"{nm}|{'inf' if Lm is None else Lm}"]; ax.imshow(p.T, extent=e, origin="lower", cmap="viridis", vmin=0, vmax=1)
            for (hx, hy), n in zip(cz["hole_centers_um"], q["holes"]):
                ax.add_patch(plt.Circle((hx, hy), D / 2, fc="white", ec="k", lw=.5))
                if n: ax.text(hx, hy, str(abs(n)), ha="center", va="center", fontsize=7.5)
            v = np.array(q["inter"]).reshape(-1, 2); ax.plot(v[:, 0], v[:, 1], "o", mfc="none", mec=C["orange"], ms=8, mew=1.5)
            ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{t}: {len(v)}", pad=4)
    for a, s in zip(A.flat, "abcdefgh"): lab(a, f"({s})", .12)
    fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.01, wspace=.06, hspace=.16); save(fig, "figS4_cooling")


def fig_s2():
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5)); per = 1 / P.F_RES_HZ / P.TAU_0_S
    for f, c, s, l in (("anti15_B0", C["grey"], "-", "holes, no flux"), ("anti15_B8", C["orange"], "--", "holes, 8 quanta in holes"),
                    ("anti15_B12", C["blue"], "-", "holes, 4 more between")):
        z = np.load(f"data/ac_loss/{f}_I1000.npz"); j = L(f"ac_loss/{f}_I1000"); t = z["t"] / per; m = (t >= 1.5) & (t <= 2.5)
        ax[0].plot(z["I"][m] / 1e3, z["V"][m] * j["V0_V"] * 1e6, s, color=c, label=l, lw=1.2)
    ax[0].set_xlabel("drive current (mA)"); ax[0].set_ylabel("voltage (µV)"); ax[0].set_ylim(-5, 9.5); ax[0].legend(loc="upper left"); lab(ax[0], "(a)")
    v = np.load("data/validity.npz"); y, K, i = v["G_y"], v["G_K"], v["G_id"]
    ax[1].semilogy(y[i == 1], K[i == 1], color=C["blue"], label="center strip"); m = (i == 2) & (y < 40)
    ax[1].semilogy(y[m], K[m], color=C["verm"], label="ground plane"); m = (i == 0) & (y > -40); ax[1].semilogy(y[m], K[m], color=C["verm"])
    ax[1].set_xlim(-30, 30); ax[1].set_ylim(1e-2, 60); ax[1].set_xlabel("position across resonator (µm)"); ax[1].set_ylabel("current factor $g$")
    ax[1].legend(loc="upper right", ncol=2); lab(ax[1], "(b)")
    fig.subplots_adjust(left=.085, right=.985, top=.91, bottom=.18, wspace=.28); save(fig, "figS2_drive_current")


def fig_s3():
    v = np.load("data/validity.npz"); x = v["B_x"] * 1e9; i = len(x) // 2
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.45))
    ax[0].plot(x, v["B_f2"][:, i] / 1e9, color=C["verm"], label="upper line"); ax[0].plot(x, v["B_f1"][:, i] / 1e9, color=C["blue"], label="lower line")
    ax[0].axhline(2.87, color="k", lw=.8, ls=":");     ax[0].set_ylim(2.3, 4.0); ax[0].set_xlim(-200, 200); ax[0].set_xlabel("NV position along $x$ (nm)"); ax[0].set_ylabel("NV frequency (GHz)"); ax[0].legend(loc="upper right", ncol=2); lab(ax[0], "(a)")
    ax[1].plot(x, v["B_base"][:, i] / 1e4, color=C["grey"], ls="--", label="Eq. (4), field ignored"); ax[1].plot(x, v["B_full"][:, i] / 1e4, color=C["blue"], label="full spin model")
    ax[1].set_xlim(-200, 200); ax[1].set_ylim(0, 7); ax[1].set_xlabel("NV position along $x$ (nm)"); ax[1].set_ylabel("added NV rate ($10^4$/s)"); ax[1].legend(loc="upper right"); lab(ax[1], "(b)")
    fig.subplots_adjust(left=.085, right=.985, top=.91, bottom=.19, wspace=.28); save(fig, "figS3_spin_levels")


def fig_s1():
    fig = plt.figure(figsize=(W, 2.4)); c = L("core_check"); o = L("observables"); k = np.linspace(0, 3, 100)
    ax = fig.add_axes([.075, .19, .235, .70]); f = lambda q: 1 / (1 + q**2)
    ax.semilogy(k, f(k), "--", color=C["grey"], label="no core")
    ax.semilogy(k, f(k) * ph.core_form(50e-9, 50e-9)(k / 50e-9), color=C["blue"], label="used here")
    ax.semilogy(c["k_xi"], c["GL"], "o", color=C["verm"], ms=4.5, mfc="none", label="full solution")
    ax.set_ylim(1.5e-3, 1.3); ax.set_xlim(0, 3.1); ax.set_xlabel(r"wave number $\times$ core length"); ax.set_ylabel("field (relative)", labelpad=1)
    ax.legend(loc="lower left", borderaxespad=.2, labelspacing=.25); lab(ax, "(a)")
    r = o["vs_kp"]; kp = [q["kp"] for q in r]; ax = fig.add_axes([.40, .19, .20, .70])
    ax.loglog(kp, [q["invT1"] for q in r], color=C["blue"], label="relaxation"); ax.loglog(kp, [q["echo_rate"] for q in r], "--", color=C["green"], label="echo decay")
    ax.axhspan(1e4, 2e7, color=C["green"], alpha=.1, lw=0); ax.set_ylim(1e2, 1e13); ax.set_yticks([1e2, 1e5, 1e8]); ax.set_xticks([1e-9, 1e-6, 1e-3])
    ax.set_xlabel("pinning stiffness (N/m)"); ax.set_ylabel("NV rate (1/s)", labelpad=1)
    a = ax.twinx(); a.semilogx(kp, [100 * q["blur_frac"] for q in r], ":", color=C["orange"]); a.set_ylim(0, 130); a.set_yticks([0, 50, 100]); a.set_ylabel("image blur (%)", color="#a86f00", labelpad=1)
    ax.plot([], [], ":", color=C["orange"], label="image blur"); ax.legend(loc="upper left", borderaxespad=.2, labelspacing=.25); lab(ax, "(b)")
    ax = fig.add_axes([.765, .19, .225, .70]); T = np.array(o["T_K"])
    ax.semilogy(T, o["vortex_invT1_viscous"], color=C["blue"], label="constant drag")
    ax.semilogy(T, o["vortex_invT1_BS_drag"], "--", color=C["blue"], label="falling drag")
    ax.semilogy(T, o["qp_invT1"], color=C["green"], label="film only")
    ax.set_xlim(.6, 4.2); ax.set_ylim(1e-3, 1e10); ax.set_yticks([1e-3, 1, 1e3]); ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("temperature (K)"); ax.set_ylabel("NV rate (1/s)", labelpad=1); ax.legend(loc="upper left", borderaxespad=.2, labelspacing=.25); lab(ax, "(c)")
    save(fig, "figS1_core_readout")


if __name__ == "__main__":
    for w_ in sys.argv[1:] or ["idea", "vortex", "maps", "tests", "trust", "s1", "s2", "s3", "s4"]:
        globals()[f"fig_{w_}"]()
