"""Part 2: Pythia (Angantyr, O-O) has NO collective flow. Add flow with a simple afterburner and
compare with / without flow, with / without non-flow (event mixing removes non-flow).

usage:  python 02_pythia_afterburner.py [--nev 2000] [--v2max 0.10] [--mult-min 60]"""
import argparse, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pythia8mc import Pythia
import flowlib as f

ap = argparse.ArgumentParser()
ap.add_argument("--nev", type=int, default=3000)
ap.add_argument("--v2max", type=float, default=0.20, help="v2 plateau (pT > 2 GeV); v2 rises linearly below")
ap.add_argument("--mult-min", type=int, default=60, help="min charged mult. in |eta|<2.5, pT>0.2")
a = ap.parse_args()

# ---- 1. generate O-O events with Angantyr (no hydro, no flow in the generator!)
py = Pythia("", False)
for s in ["Beams:idA = 1000080160", "Beams:idB = 1000080160", "Beams:eCM = 5360.",
          "HeavyIon:mode = 1", "SoftQCD:all = on", "Next:numberCount = 0",
          "HeavyIon:SigFitNGen = 20", "Random:setSeed = on", "Random:seed = 42"]:
    py.readString(s)
py.init()
events = []                                   # list of (phi, eta, pt)
while len(events) < a.nev:
    if not py.next(): continue
    P = [(q.phi(), q.eta(), q.pT()) for q in py.event
         if q.isFinal() and q.isCharged() and abs(q.eta()) < 2.5 and q.pT() > 0.2]
    if len(P) >= a.mult_min:
        events.append(tuple(np.array(c) for c in zip(*P)))
print(f"{len(events)} events, <Nch> = {np.mean([len(e[0]) for e in events]):.0f}")

rng = np.random.default_rng(7)
v2fun = f.v2_pt_shape(a.v2max)

# ---- 2. four samples: {no flow, flow} x {with non-flow, without non-flow (mixed events)}
def mixed(events):
    """Event mixing: every particle comes from a *different* event -> no non-flow left."""
    pool = np.concatenate([np.column_stack(e) for e in events])
    rng.shuffle(pool)
    out, i = [], 0
    for e in events:
        m = len(e[0]); out.append(tuple(pool[i:i + m].T)); i += m
    return out

def add_flow(events):
    out = []
    for phi, eta, pt in events:
        out.append((f.flow_shift(phi, pt, rng.uniform(-np.pi, np.pi), v2fun), eta, pt))
    return out

samples = {"no flow, with non-flow": events,
           "flow, with non-flow": add_flow(events),
           "flow, no non-flow (mixed)": add_flow(mixed(events)),
           "no flow, no non-flow (mixed)": mixed(events)}

print(f"\n{'sample':32s} {'v2{2}':>8s} {'v2{2,gap>1}':>12s} {'v2{4}':>8s}")
for name, ev in samples.items():
    phis = [e[0] for e in ev]; etas = [e[1] for e in ev]
    print(f"{name:32s} {f.vn_2pc(phis):8.4f} {f.vn_2pc_gap(phis, etas, gap=1.0):12.4f} {f.vn_4pc(phis):8.4f}")

# ---- 3. the key plot: single events vs average, with flow
fig, ax = plt.subplots(1, 4, figsize=(16, 3.4), sharey=False)
ev = samples["flow, no non-flow (mixed)"]
big = sorted(range(len(ev)), key=lambda i: -len(ev[i][0]))[:3]
x = np.linspace(-np.pi, np.pi, 200)
for k, i in enumerate(big):
    phi = ev[i][0]; N = phi.size; Q2 = f.qvec(phi, 2)
    ax[k].hist(phi, 24, range=(-np.pi, np.pi), histtype="step", lw=1.5)
    # cosine reconstructed from the event's own Q2 vector (event-plane estimate)
    ax[k].plot(x, N / 24 * 2 * np.pi / (2 * np.pi) * (1 + 2 * abs(Q2) / N * np.cos(2 * (x - np.angle(Q2) / 2))),
               "k--", lw=1, label=r"$1+2v_2^{obs}\cos2(\varphi-\Psi_2^{obs})$")
    ax[k].set_title(f"single event (N={N})"); ax[k].set_xlabel(r"$\varphi$")
ax[0].legend(fontsize=7)
ax[3].hist(np.concatenate([e[0] for e in ev]), 24, range=(-np.pi, np.pi), histtype="step", lw=1.5, color="C3")
ax[3].set_title(f"all {len(ev)} events summed"); ax[3].set_xlabel(r"$\varphi$")
ax[3].set_ylim(0)
plt.tight_layout(); plt.savefig("pythia_phi_single_vs_average.png", dpi=120)
print("saved pythia_phi_single_vs_average.png")
