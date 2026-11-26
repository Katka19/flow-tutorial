"""Part 3 (hydro-inspired): blast-wave Monte Carlo. Thermal particles (temperature T) are emitted from a
fluid that expands radially with velocity beta = tanh(rho), rho = rho0 * (r/R) * (1 + 2 rho2 cos 2 phi_s).
 - rho0  -> RADIAL flow : <pT> grows with particle mass  (mass ordering)
 - rho2  -> ELLIPTIC flow: v2(pT) with mass ordering (heavier particles have smaller v2 at fixed pT)
Simplifications (say them out loud to students!): transverse boost only, no Cooper-Frye flux factor,
no resonance decays, no longitudinal dynamics, no freeze-out hypersurface (emission from whole disc).

usage: python 03_blastwave_radial_flow.py [--T 0.15] [--rho0 0.8] [--rho2 0.06] [--n 400000]"""
import argparse, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=float, default=0.15, help="freeze-out temperature [GeV]")
ap.add_argument("--rho0", type=float, default=0.8, help="radial flow strength (0 = static thermal source)")
ap.add_argument("--rho2", type=float, default=0.06, help="elliptic modulation of the flow")
ap.add_argument("--n", type=int, default=400000)
a = ap.parse_args()
rng = np.random.default_rng(11)
MASS = {"pi": 0.1396, "K": 0.4937, "p": 0.9383}

def thermal_momentum(m, T, n):
    """Sample |p*| from  p^2 exp(-E/T) (Boltzmann) by inverse-CDF on a grid; isotropic direction."""
    p = np.linspace(0, 12 * T + 5 * m, 20000)
    w = p ** 2 * np.exp(-np.sqrt(p ** 2 + m ** 2) / T)
    cdf = np.cumsum(w); cdf /= cdf[-1]
    pm = np.interp(rng.uniform(0, 1, n), cdf, p)
    cost = rng.uniform(-1, 1, n); ph = rng.uniform(0, 2 * np.pi, n); s = np.sqrt(1 - cost ** 2)
    return pm * s * np.cos(ph), pm * s * np.sin(ph), pm * cost

def emit(m, n, T, rho0, rho2, psi=0.0):
    """Emit n particles of mass m; return pT, phi, rapidity (lab) for one 'event' with plane psi."""
    r = np.sqrt(rng.uniform(0, 1, n))                # uniform disc, R = 1
    phis = rng.uniform(-np.pi, np.pi, n)             # position angle = flow direction
    rho = rho0 * r * (1 + 2 * rho2 * np.cos(2 * (phis - psi)))
    beta = np.tanh(rho); gam = 1 / np.sqrt(1 - beta ** 2)
    px, py, pz = thermal_momentum(m, T, n)
    E = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2)
    bx, by = beta * np.cos(phis), beta * np.sin(phis)
    bp = bx * px + by * py                           # boost along (bx, by)
    b2 = beta ** 2 + 1e-30
    c = (gam - 1) * bp / b2 + gam * E
    pxl, pyl = px + c * bx, py + c * by
    El = gam * (E + bp)
    y = 0.5 * np.log((El + pz) / (El - pz))
    sel = np.abs(y) < 0.5
    return np.hypot(pxl, pyl)[sel], np.arctan2(pyl, pxl)[sel], y[sel]

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
bins = np.linspace(0, 3, 16); mid = 0.5 * (bins[1:] + bins[:-1])
print(f"{'species':8s} {'<pT> rho0=0':>12s} {'<pT> rho0=%.2f' % a.rho0:>14s}")
for k, (name, m) in enumerate(MASS.items()):
    pt0, _, _ = emit(m, a.n, a.T, 0.0, 0.0)
    pt, phi, _ = emit(m, a.n, a.T, a.rho0, a.rho2)
    print(f"{name:8s} {pt0.mean():12.3f} {pt.mean():14.3f}")
    ax[0].hist(pt, bins=50, range=(0, 3), histtype="step", density=True, label=name, color=f"C{k}")
    ax[0].hist(pt0, bins=50, range=(0, 3), histtype="step", density=True, ls=":", color=f"C{k}")
    idx = np.digitize(pt, bins) - 1
    v2 = [np.mean(np.cos(2 * phi[idx == i])) if np.any(idx == i) else np.nan for i in range(len(mid))]
    ax[2].plot(mid, v2, "o-", label=name, color=f"C{k}")
    ax[1].bar(k, pt.mean(), color=f"C{k}", alpha=.6); ax[1].plot([k - .4, k + .4], [pt0.mean()] * 2, "k:")
ax[0].set_yscale("log"); ax[0].set_xlabel(r"$p_T$ [GeV]"); ax[0].set_title("spectra (dotted: no flow)"); ax[0].legend()
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(MASS.keys()); ax[1].set_ylabel(r"$\langle p_T\rangle$ [GeV]")
ax[1].set_title("radial flow: <pT> vs mass (dotted: no flow)")
ax[2].set_xlabel(r"$p_T$ [GeV]"); ax[2].set_ylabel(r"$v_2$"); ax[2].set_title("elliptic flow: mass ordering"); ax[2].legend()
plt.tight_layout(); plt.savefig("blastwave_radial_elliptic.png", dpi=120)
print("saved blastwave_radial_elliptic.png")
