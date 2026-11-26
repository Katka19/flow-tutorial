# Flow hands-on: from single events to v2 (toy MC, Pythia + afterburner, blast wave)

Open in GitHub Codespaces (Code -> Codespaces -> Create). Dependencies install automatically
(`numpy`, `matplotlib`, `pythia8mc`). Everything runs from the terminal: `python <script>.py`.

## Part 1 - toy events (`01_toy_flow.py`, seconds)
Events are sampled from dN/dphi ~ 1 + 2 v2 cos 2(phi - Psi) with a *random* Psi per event.
1. Run with V2=0.10. Look at `toy_single_vs_average.png`: single events show a cosine, the sum is flat. Why?
2. Lower MULT to 100, then 30. When can you no longer see the cosine? How does the dashed (Q-vector) curve behave?
3. `toy_psi_and_q2.png`: why is the observed event-plane angle flat? Why is |Q2|/M not zero for V2=0?
4. Set V2=0 -> what do v2{2} and v2{4} give? (sign of c2{2}, sqrt of a negative number...)
5. Switch on NONFLOW="pairs", then "dijet" (V2=0 and V2=0.05). Which of v2{2}, v2{4} is more robust? Why?
6. Make V2 fluctuate event by event (edit `toy_event`) and see v2{2} vs v2{4}.

## Part 2 - Pythia + flow afterburner (`02_pythia_afterburner.py`, ~1.5 min)
Angantyr O-O at 5.36 TeV: there is *no* collective flow in the generator, only non-flow
(jets, resonance decays, strings, momentum conservation). The script then
- adds flow by azimuthal shifting (`flowlib.flow_shift`, v2(pT) linear up to 2 GeV, random Psi per event),
- removes non-flow by event mixing (each particle taken from a different event).
It prints v2{2}, v2{2 with |deta|>1 gap} and v2{4} for the 2x2 combinations {flow, no flow} x {non-flow, none}.
1. Does Pythia alone give v2{2} != 0? Does the eta gap reduce it?
2. How much of the input v2 do you recover with non-flow present?
3. Run with more events (`--nev 5000`) and higher cut (`--mult-min 150`): what happens to the "mixed, no flow" numbers? (They are the statistical noise floor.)
4. Why is v2{4} for the no-flow samples not zero? (4th root of noise!)
Caveat to discuss: the afterburner is *imposed* flow, not generated dynamics.

## Part 3 - blast wave (`03_blastwave_radial_flow.py`, seconds)
Thermal emission (T=150 MeV) from a boosted source, beta = tanh(rho0 r/R (1+2 rho2 cos 2phi)).
1. rho0=0 vs 0.8: how do <pT> of pi, K, p change? Why does the proton change most?
2. rho2=0 -> v2 = ? Increase rho2.
3. v2(pT) of pi, K, p: mass ordering at low pT. Compare with data.
Simplifications: transverse boost only, no Cooper-Frye flux factor, no resonance decays.

## Next step: real hydro (instructor/advanced)
See the list in the discussion; MUSIC / vHLLE / Trajectum / JETSCAPE need more setup than Codespaces + pip.
