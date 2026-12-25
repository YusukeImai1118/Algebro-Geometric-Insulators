# Beyond Chern Numbers: Algebro-Geometric Rigidity of Bloch Wavefunctions — Simulations & Figure Reproduction

Numerical simulation and figure-generation code accompanying the manuscript:

> **Beyond Chern Numbers: Algebro-Geometric Rigidity of Bloch Wavefunctions**

---

## Overview

In two dimensions, the first Chern number $C \in \mathbb{Z}$ classifies Bloch bands topologically without specifying their internal wavefunction geometry. In the minimal-spread ("ideal" or near-ideal, $K \to |C|$) regime on a single-site $N$-state 2D Bravais lattice, the genus-$1$ Brillouin-zone elliptic curve $E_\tau = \mathbb{C}/(\mathbb{Z} + \tau\mathbb{Z})$ imposes algebro-geometric constraints across $d = |C|$: an active orbital-rank bound $2 \le r \le \min(N, d)$, a rank-$r$ chiral Wronskian of total winding $rC$ (giving $d^2$ simple zeros on $\mathbf{k}_0 + E_\tau[d]$ for complete systems $r = d$), and irreducibility of active $(r-1)$-band complements ($r \ge 3$) with a positive subband-splitting weight cost.

This repository reproduces the five tight-binding numerical experiments and generates the vector `.eps` / `.pdf` and raster `.png` figures (Figs. 1–3, Fig. S1, and Fig. S2, corresponding to Table S2 of the Supplemental Material):

1. **Experiment 1 (`Fig. 2(a,b)`) — $|C|=1$ Curvature Concentration vs. $|C|=2$ Convergence**:
   L-BFGS minimization of $K$ in $N=2$ single-site models $H(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\bm{\sigma}$ with hopping cutoff $|\mathbf{R}|_\infty \le R_{\mathrm{cut}} \in \{1, 2, 3, 4\}$ under a Berg–Lüscher sector constraint. For $|C|=1$, lowering $K = 1.130 \to 1.014$ increases $\max_{\mathbf{k}}|\Omega|/\langle|\Omega|\rangle$ from $19.0$ to $261.8$, whereas $|C|=2$ approaches $K \simeq 2.000$ ($2.000003$) with peak ratio $2.19$.
2. **Experiment 2 (`Fig. 2(c,d)`) — $|C|=2, N=3$ Orbital Collapse, Antipodal State Locking, and Quasi-Dark Minima**:
   Short-range ($R_{\mathrm{cut}} = 2, 3$) $3$-band model with inversion-breaking dispersion ($95.1\%$ asymmetry $E_1(\mathbf{k}) \neq E_1(-\mathbf{k})$), showing $0.99998$ mean antipodal overlap $|\langle u(\mathbf{q})|u(-\mathbf{q})\rangle|$, third $\mathrm{BZ}$-averaged orbital density-matrix eigenvalue $< 10^{-6}$, and four quasi-dark local minima ($\mathrm{Tr}\,g \le 2.8 \times 10^{-4}$) at $E_\tau[2]$.
3. **Experiment 3 (`Fig. 3(a,b)`) — $|C|=3, N=3$ Plane-Cubic Approximation, $9$ Plücker–Hesse Vortices, and Subband Splitting**:
   Short-range ($R_{\mathrm{cut}} = 2$) $3$-band model ($K = 3.075$) with $\min_{\mathrm{mesh}}\mathrm{Tr}\,g = 0.044$, $(n_+, n_-) = (9, 0)$ plaquette vortices of $W_+(\mathbf{k})$ near $E_\tau[3]$, and variational finite-range subband-splitting excesses $K_a + K_b - 3 \approx 1.68$ for $(0, -3)$ and $\approx 3.06$ for $(-1, -2)$.
4. **Experiment 4 (`Fig. S1(a,b)`) — Oblique Elliptic Modulus $\tau = 0.28 + 0.92i$ and Picard Shift**:
   Short-range ($R_{\mathrm{cut}} = 2$) $3$-band model exhibiting $\ge 84.4\%$ maximum-norm discrepancy across all $15$ nontrivial constant-basis operations in $D_4 \times \{1, \mathcal{T}\}$, yielding $\langle\tau_{\mathrm{est}}(\mathbf{k})\rangle = 0.28 + 0.94i$ from $g_{\mu\nu}(\mathbf{k})$ and $(n_+, n_-) = (9, 0)$ plaquette vortices near $\mathbf{k}_0 + E_\tau[3]$.
5. **Experiment 5 (`Fig. S2(a,b)`) — $C = +4, N = 4$ Elliptic-Quartic Simulation and $d^2$ Torsion Cosets**:
   Short-range ($R_{\mathrm{cut}} = 2$, $K = 4.093$, $\min_{\mathrm{mesh}}\mathrm{Tr}\,g = 0.129$, and $R_{\mathrm{cut}} = 4$, $K = 4.008$) $4$-band simulation identifying $(n_+, n_-) = (16, 0)$ plaquette vortices of $W_4(\mathbf{k})$ near $\mathbf{k}_0 + E_\tau[4]$, plotted alongside analytical $d = r = 2, 3, 4, 5$ ($4, 9, 16, 25$) torsion cosets.

---

## Repository Contents

- `simulate_trichotomy.py`: Tight-binding simulation script running Experiments 1–5 and writing `simulation_summary.json` and `simulation_grids.npz`.
- `make_figures.py`: Generates `fig1_trichotomy`, `fig2_bubbling_cloning`, `fig3_hesse_vortices`, `figS1_oblique_moduli`, and `figS2_general_torsion` in `.eps`, `.pdf`, and `.png` formats inside `figures/`.
- `simulation_summary.json`: Numerical summary output corresponding to Table S2 of the Supplemental Material.
- `requirements.txt`: Python dependencies (`numpy`, `scipy`, `matplotlib`).
- `LICENSE`: MIT License.

---

## Quick Start & Reproduction

### 1. Install dependencies (Python 3.10+)

```bash
pip install -r requirements.txt
```

### 2. Run all tight-binding simulations

```bash
python simulate_trichotomy.py
```

### 3. Generate all figures

```bash
python make_figures.py
```
