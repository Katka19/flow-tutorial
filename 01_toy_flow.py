"""Part 1: toy events. Single events vs average, flow vs non-flow, v2{2} vs v2{4}.
Change the parameters in the CONFIG block and re-run!   usage: python 01_toy_flow.py"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import flowlib as f

# ------------------------------ CONFIG: play with these ------------------------------
MULT   = 1000      # particles per event
V2     = 0.10      # elliptic flow (0 = no flow)
V3     = 0.00      # triangular flow
NONFLOW = "none"   # "none" | "pairs" (resonance-like) | "dijet" (back-to-back jets)
FRAC_NF = 0.10     # fraction of particles in non-flow clusters
NEVENTS = 3000
# --------------------------------------------------------------------------------------
rng = np.random.default_rng(1)
events = [f.toy_event(MULT, V2, V3, NONFLOW, FRAC_NF, rng) for _ in range(NEVENTS)]
x = np.linspace(-np.pi, np.pi, 200)

fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
for k in range(3):                                          # three single events
    phi = events[k]; Q2 = f.qvec(phi, 2); N = phi.size
    ax[k].hist(phi, 24, range=(-np.pi, np.pi), histtype="step", lw=1.5)
    ax[k].plot(x, N / 24 * (1 + 2 * abs(Q2) / N * np.cos(2 * (x - np.angle(Q2) / 2))), "k--", lw=1)
    ax[k].set_title(f"event {k}:  $\\Psi_2^{{obs}}$={np.angle(Q2)/2:+.2f}")
    ax[k].set_xlabel(r"$\varphi$")
ax[3].hist(np.concatenate(events), 24, range=(-np.pi, np.pi), histtype="step", lw=1.5, color="C3")
ax[3].set_ylim(0); ax[3].set_title(f"sum of {NEVENTS} events"); ax[3].set_xlabel(r"$\varphi$")
plt.tight_layout(); plt.savefig("toy_single_vs_average.png", dpi=120)

# distribution of the observed event-plane angle and of v2^obs = |Q2|/M
psi_obs = [np.angle(f.qvec(e, 2)) / 2 for e in events]
v2_obs = [abs(f.qvec(e, 2)) / e.size for e in events]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].hist(psi_obs, 30); ax[0].set_xlabel(r"$\Psi_2^{obs}$ (flat: no preferred direction!)")
ax[1].hist(v2_obs, 30);  ax[1].set_xlabel(r"$|Q_2|/M$")
plt.tight_layout(); plt.savefig("toy_psi_and_q2.png", dpi=120)

print(f"v2 input = {V2},  nonflow = {NONFLOW}")
print(f"v2{{2}} = {f.vn_2pc(events):.4f}")
print(f"v2{{4}} = {f.vn_4pc(events):.4f}   (nan = 4-particle cumulant has the wrong sign)")
