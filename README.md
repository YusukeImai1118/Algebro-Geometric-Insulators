# Algebro-Geometric Insulators: Tight-Binding Simulations & Figure Reproduction

Numerical simulation and publication-figure generation suite accompanying the manuscript:

> **Algebro-Geometric Insulators: Riemann–Roch Laws, Antipodal State Locking, and Wronskian Vortices Across Chern Numbers**

---

## Overview

Whereas topological band theory classifies 2D Chern bands by $C \in \mathbb{Z}$ as integer multiples of an elementary monopole, minimal-spread ("ideal" or near-ideal, $K \to |C|$) bands on a single-site $N$-state 2D Bravais lattice are governed across arbitrary Chern magnitudes $d = |C|$ by the algebraic geometry of the genus-$1$ Brillouin-zone elliptic curve $E_\tau = \mathbb{C}/(\mathbb{Z} + \tau\mathbb{Z})$: active orbital ranks $2 \le r \le \min(N, d)$, rank-$r$ chiral Wronskian index $rC$ (yielding $d^2$ simple torsion vortices on $\mathbf{k}_0 + E_\tau[d]$ for complete bands $r = d$), and irreducible active $(r-1)$-band complements with strictly positive subband-splitting weight costs.

This repository reproduces all five short-range tight-binding numerical experiments and generates all vector `.eps` / `.pdf` and raster `.png` figures (Figs. 1–3, Fig. S1, and Fig. S2, plus the quantitative benchmarks in Table S2):

1. **Experiment 1 — $|C|=1$ Metric Blow-up & Berry-Curvature Bubbling vs. $|C|=2$ Smooth Convergence (`Fig. 2(a,b)`)**:
   Unbiased L-BFGS minimization of the quantum weight $K$ in $N=2$ single-site models $H(\mathbf{k}) = \mathbf{d}(\mathbf{k})\cdot\bm{\sigma}$ with hopping cutoff $|\mathbf{R}|_\infty \le R_{\mathrm{cut}} \in \{1, 2, 3, 4\}$ under a Berg–Lüscher topological sector lock. At $|C|=1$, driving $K = 1.130 \to 1.014$ causes $\max_{\mathbf{k}}|\Omega|/\langle|\Omega|\rangle$ to grow from $19.0$ to $261.8$, whereas $|C|=2$ approaches $K \simeq 2.000$ ($2.000003$) smoothly with bounded ratio $2.19$.
2. **Experiment 2 — $|C|=2, N=3$ Global Orbital Collapse, Inversion-Broken Antipodal State Locking, and $4$ Quasi-Dark Minima (`Fig. 2(c,d)`)**:
   Short-range ($R_{\mathrm{cut}} = 2, 3$) $3$-band tight-binding model with an explicit spatial-inversion-breaking dispersion ($95.1\%$ asymmetry $E_1(\mathbf{k}) \neq E_1(-\mathbf{k})$), demonstrating $0.99998$ mean antipodal state locking $|\langle u(\mathbf{q})|u(-\mathbf{q})\rangle|$, third $\mathrm{BZ}$-averaged orbital density-matrix eigenvalue $< 10^{-6}$, and four quasi-dark minima ($\mathrm{Tr}\,g \le 2.8 \times 10^{-4}$) at $E_\tau[2]$.
3. **Experiment 3 — $|C|=3, N=3$ Everywhere-Bright Optics, $9$ Plücker–Hesse Wronskian Vortices, and Atiyah Bundle Stability (`Fig. 3(a,b)`)**:
   Short-range ($R_{\mathrm{cut}} = 2$) $3$-band tight-binding truncation ($K = 3.075$) exhibiting everywhere-positive linear quantum metric ($\min_{\mathbf{k}}\mathrm{Tr}\,g = 0.044 > 0$), exact gauge-invariant plaquette detection of $(n_+, n_-) = (9, 0)$ chiral Wronskian vortices near $E_\tau[3]$, and variational finite-range subband-splitting excesses $K_a + K_b - 3 \approx 1.68$ in the $(0, -3)$ sector and $\approx 3.06$ in the $(-1, -2)$ sector.
4. **Experiment 4 — Symmetry-Broken Oblique Elliptic Modulus $\tau = 0.28 + 0.92i$ and Picard Shift (`Fig. S1(a,b)`)**:
   Short-range ($R_{\mathrm{cut}} = 2$) $3$-band model violating all $15$ nontrivial constant-basis spatial and magnetic point-group symmetries in $D_4 \times \{1, \mathcal{T}\}$ by $\ge 84.4\%$, estimating $\langle\tau_{\mathrm{est}}(\mathbf{k})\rangle = 0.28 + 0.94i$ directly from $g_{\mu\nu}(\mathbf{k})$ and preserving $(n_+, n_-) = (9, 0)$ vortices near the Abel-shifted Hesse coset $\mathbf{k}_0 + E_\tau[3]$.
5. **Experiment 5 — Higher-Chern Complete-System $d^2$ Torsion Law: $C = +4, N = 4$ Elliptic Quartic (`Fig. S2(a,b)`)**:
   Short-range ($R_{\mathrm{cut}} = 2$, $K = 4.093$, $\min_{\mathbf{k}}\mathrm{Tr}\,g = 0.129 > 0$, and $R_{\mathrm{cut}} = 4$, $K = 4.008$) $4$-band tight-binding realization of an elliptic quartic normal curve in $\mathbb{CP}^3$, confirming $(n_+, n_-) = (16, 0)$ simple positive vortices of the rank-$4$ chiral Wronskian $W_4(\mathbf{k})$ tracking the centered $4 \times 4$ torsion grid $\mathbf{k}_0 + E_\tau[4]$, alongside analytical $d = r = 2, 3, 4, 5$ ($4, 9, 16, 25$) torsion cosets.

---

## Repository Contents

- `simulate_trichotomy.py` — Self-contained tight-binding simulation script running Experiments 1–5 and outputting `simulation_summary.json` and `simulation_grids.npz`.
- `make_figures.py` — Generates publication-ready figures (`fig1_trichotomy`, `fig2_bubbling_cloning`, `fig3_hesse_vortices`, `figS1_oblique_moduli`, `figS2_general_torsion`) in `.eps` (APS/PRL vector Type-42), `.pdf` (arXiv vector), and `.png` (300 DPI preview) formats inside `figures/`.
- `simulation_summary.json` — Reference quantitative benchmark output corresponding to Table S2 of the Supplemental Material.
- `requirements.txt` — Minimal Python package dependencies (`numpy`, `scipy`, `matplotlib`).
- `LICENSE` — MIT License.

---

## Quick Start & Reproduction

### 1. Install dependencies (Python 3.10+)

```bash
pip install -r requirements.txt
```

### 2. Run all tight-binding simulations (~30–60 seconds on a standard CPU)

```bash
python simulate_trichotomy.py
```

This regenerates `simulation_summary.json` and `simulation_grids.npz`.

### 3. Generate all manuscript and Supplemental Material figures

```bash
python make_figures.py
```

All `.eps`, `.pdf`, and `.png` figures are written to the `figures/` directory.
