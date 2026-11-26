"""Small helper library for the flow exercise (numpy only, plus pythia8mc for part 2)."""
import numpy as np

rng = np.random.default_rng()

# ---------------------------------------------------------------- sampling
def sample_phi(n, vn, psi, rng=rng):
    """Sample n azimuthal angles from dN/dphi ~ 1 + 2 sum_n v_n cos(n(phi - Psi_n)).
    vn  : dict {harmonic: value}, e.g. {2: 0.1, 3: 0.03}
    psi : dict {harmonic: angle}
    Accept-reject sampling."""
    out = np.empty(0)
    vmax = 1 + 2 * sum(abs(v) for v in vn.values())
    while out.size < n:
        phi = rng.uniform(-np.pi, np.pi, 2 * n + 10)
        w = 1 + 2 * sum(v * np.cos(k * (phi - psi[k])) for k, v in vn.items())
        out = np.concatenate([out, phi[rng.uniform(0, vmax, phi.size) < w]])
    return out[:n]

# ------------------------------------------------------------ toy events
def toy_event(mult=300, v2=0.0, v3=0.0, nonflow="none", frac_nf=0.1, rng=rng):
    """One toy event: returns array of phi.
    - flow: v2, v3 with a random symmetry-plane angle per event
    - nonflow: 'none' | 'pairs' (resonance-like decays, close in phi)
               | 'dijet' (back-to-back clusters)
    frac_nf : fraction of particles that belong to a nonflow cluster"""
    n_nf = int(frac_nf * mult) if nonflow != "none" else 0
    n_bulk = mult - n_nf
    psi = {2: rng.uniform(-np.pi, np.pi), 3: rng.uniform(-np.pi, np.pi)}
    vn = {k: v for k, v in ((2, v2), (3, v3)) if v != 0}
    phi = sample_phi(n_bulk, vn, psi, rng) if vn else rng.uniform(-np.pi, np.pi, n_bulk)
    if nonflow == "pairs":      # n_nf/2 pairs, each pair separated by ~0.3 rad
        a = rng.uniform(-np.pi, np.pi, n_nf // 2)
        b = a + rng.normal(0, 0.3, a.size)
        phi = np.concatenate([phi, a, b])
    elif nonflow == "dijet":    # a few jets: each ~5 particles near phi0, 5 near phi0+pi
        njet = max(1, n_nf // 10)
        p0 = rng.uniform(-np.pi, np.pi, njet)
        near = (p0[:, None] + rng.normal(0, 0.3, (njet, 5))).ravel()
        away = (p0[:, None] + np.pi + rng.normal(0, 0.4, (njet, 5))).ravel()
        phi = np.concatenate([phi, near, away])
    return np.angle(np.exp(1j * phi))      # wrap to (-pi, pi]

# ------------------------------------------------------------- observables
def qvec(phi, n):
    """Flow vector Q_n = sum exp(i n phi)  (complex)."""
    return np.sum(np.exp(1j * n * phi))

def vn_2pc(events, n=2, gap=None):
    """v_n{2} from the two-particle cumulant: <<cos n(phi1-phi2)>> over all pairs.
    Uses Q-vectors: <2> = (|Q|^2 - M)/(M(M-1)), weighted by number of pairs."""
    num, den = 0.0, 0.0
    for phi in events:
        M = phi.size
        Q = qvec(phi, n)
        num += abs(Q) ** 2 - M
        den += M * (M - 1)
    c2 = num / den
    return np.sqrt(c2) if c2 > 0 else 0.0   # c2<0 (pure statistical noise) -> report 0

def vn_4pc(events, n=2):
    """v_n{4} from the four-particle cumulant (standard Q-vector formulas, Borghini et al.)."""
    s2, s4, w2, w4 = 0.0, 0.0, 0.0, 0.0
    for phi in events:
        M = phi.size
        if M < 4: continue
        Qn, Q2n = qvec(phi, n), qvec(phi, 2 * n)
        two = (abs(Qn) ** 2 - M)
        # four-particle correlation numerator (standard Q-vector formula)
        four = (abs(Qn) ** 4 + abs(Q2n) ** 2 - 2 * (Q2n * np.conj(Qn) ** 2).real
                - 4 * (M - 2) * abs(Qn) ** 2 + 2 * M * (M - 3))
        s2 += two; w2 += M * (M - 1)
        s4 += four; w4 += M * (M - 1) * (M - 2) * (M - 3)
    c2, c4 = s2 / w2, s4 / w4
    c4cum = c4 - 2 * c2 ** 2
    return (-c4cum) ** 0.25 if c4cum < 0 else np.nan

def vn_2pc_gap(phis, etas, n=2, gap=1.0):
    """v_n{2} using only pairs with |eta1-eta2| > gap  (suppresses short-range nonflow)."""
    num, den = 0.0, 0
    for phi, eta in zip(phis, etas):
        d = np.abs(eta[:, None] - eta[None, :]) > gap
        c = np.cos(n * (phi[:, None] - phi[None, :]))
        num += c[d].sum(); den += d.sum()
    c2 = num / den if den else 0.0
    return np.sqrt(c2) if c2 > 0 else 0.0

# ------------------------------------------------------------- afterburner
def flow_shift(phi, pt, psi, v2_of_pt, iters=8):
    """'Flow afterburner' by azimuthal shifting: move each particle from phi to phi' such that a
    uniform input distribution becomes dN/dphi' ~ 1 + 2 v2(pT) cos 2(phi'-Psi).
    Solves  phi = phi' + v2 sin(2(phi'-Psi))  by Newton iteration. Smooth shift -> keeps
    the particles' original (non-flow) correlations nearly intact."""
    v2 = v2_of_pt(pt)
    new = phi.copy()
    for _ in range(iters):
        f = new + v2 * np.sin(2 * (new - psi)) - phi
        df = 1 + 2 * v2 * np.cos(2 * (new - psi))
        new -= f / df
    return np.angle(np.exp(1j * new))

def v2_pt_shape(v2max=0.20, pt_sat=2.0):
    """Simple v2(pT): linear rise, saturating at v2max for pT > pt_sat (GeV)."""
    return lambda pt: v2max * np.minimum(pt, pt_sat) / pt_sat
