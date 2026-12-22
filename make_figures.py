"""
Generate APS Physical Review Letters compliant EPS figures (prl_submission/)
and arXiv PDF figures (arxiv_submission/), plus 300 DPI PNGs for visual verification.

Strict APS/PRL conventions enforced:
  - Exact print dimensions:
      * Double-column (figure*): width = 7.00 in (17.8 cm)
      * Single-column (figure):  width = 3.375 in (8.6 cm)
  - Font sizes at 100% print scale: 7.0 - 9.5 pt serif (STIXGeneral, Type 42 vector fonts).
  - ZERO alpha transparency (all alpha=1.0 with pre-blended opaque RGB colors) so
    PostScript (.eps) output remains 100% vector for all axes, text, patches, and contours.
"""

import json
import os
import shutil
import numpy as np

os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "."), "mpl_prl_cfg")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "ps.fonttype": 42,
    "pdf.fonttype": 42,
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.75,
    "figure.dpi": 300,
})

# Pre-blended opaque pastel colormaps (replaces alpha<1 contourf for pure vector EPS!)
CMAP_PASTEL_BLUE = LinearSegmentedColormap.from_list(
    "pastel_blue", ["#ffffff", "#dbeafe", "#93c5fd", "#3b82f6"]
)
CMAP_PASTEL_GREEN = LinearSegmentedColormap.from_list(
    "pastel_green", ["#ffffff", "#dcfce7", "#86efac", "#22c55e"]
)


def save_all_formats(fig, stem, transparent_legends=None):
    eps_path = os.path.join(FIG_DIR, f"{stem}.eps")
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIG_DIR, f"{stem}.png")

    if transparent_legends:
        for leg in transparent_legends:
            leg.get_frame().set_facecolor("none")
            leg.get_frame().set_alpha(1.0)
    fig.savefig(eps_path, format="eps", bbox_inches="tight", pad_inches=0.03)

    if transparent_legends:
        for leg in transparent_legends:
            leg.get_frame().set_facecolor("white")
            leg.get_frame().set_alpha(0.45)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {eps_path}, {pdf_path}, and {png_path}")


# =============================================================================
# Fig. 1 (Double-column 7.00 in): Algebro-Geometric Insulators on E_tau
# =============================================================================
def make_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(7.00, 2.58))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.06, top=0.86, wspace=0.12)

    titles = [
        r"(a) $|C|=1$: Berry-Curvature Bubbling",
        r"(b) $|C|=2$: Antipodal State Locking",
        r"(c) $|C|=3$: 9 Plücker–Hesse Vortices",
    ]
    subtitles = [
        r"$\dim H^0(E_\tau,\mathcal{L}_1)=1$ (No deg-$1$ map $E_\tau \to \mathbb{CP}^{N-1}$)",
        r"$\dim H^0(E_\tau,\mathcal{L}_2)=2$ ($2{:}1$ cover $E_\tau \to \mathbb{CP}^1$)",
        r"$C=+3, r=3$: $\dim H^0(\mathcal{L}_3)=3$ (Cubic $E_\tau \hookrightarrow \mathbb{CP}^2$)",
    ]

    gx = np.linspace(-0.88, 0.88, 100)
    GX, GY = np.meshgrid(gx, gx)
    levels_norm = np.linspace(0.0, 1.0, 25)

    for idx, ax in enumerate(axes):
        ax.set_xlim(-1.14, 1.54)
        ax.set_ylim(-1.26, 1.54)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(0.0, 1.45, titles[idx], ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
        ax.text(0.0, 1.25, subtitles[idx], ha="center", va="center", fontsize=7.0, color="#1e293b")

        rect = Rectangle((-0.88, -0.88), 1.76, 1.76, facecolor="#ffffff", edgecolor="#334155", lw=1.0, zorder=4)
        rect.set_fill(False)
        ax.add_patch(rect)
        ax.text(0.0, -1.02, r"$k_x \in [-\pi, \pi)$", ha="center", va="center", fontsize=7.2, color="#334155")
        ax.text(-1.06, 0.0, r"$k_y$", ha="center", va="center", fontsize=7.2, color="#334155", rotation=90)

    def add_panel_cbar(ax, cf, label):
        cax = ax.inset_axes([0.96, -0.88, 0.09, 1.76], transform=ax.transData)
        cb = fig.colorbar(cf, cax=cax, ticks=[0.0, 0.5, 1.0])
        cb.ax.set_yticklabels(["0", "0.5", "1"], fontsize=6.6)
        cb.ax.tick_params(length=2.0, pad=1.8, width=0.6)
        cb.outline.set_linewidth(0.65)
        cb.outline.set_edgecolor("#334155")
        cb.set_label(label, fontsize=6.9, labelpad=2.5, color="#1e293b")
        return cb

    # Panel (a): |C|=1 metric blow-up & Berry-curvature bubbling scenario
    ax = axes[0]
    R2 = GX**2 + GY**2
    spike = np.clip(np.exp(-R2 / (0.145**2)), 0.0, 1.0)
    cf_a = ax.contourf(GX, GY, spike, levels=levels_norm, cmap="inferno")
    add_panel_cbar(ax, cf_a, r"$|\Omega(\mathbf{k})|/|\Omega|_{\max}$")
    ax.add_patch(Circle((0, 0), 0.15, fill=False, edgecolor="white", lw=1.0, ls="--", zorder=5))
    ax.text(0.0, 1.04, r"$\sup_{\mathbf{k}}\,\mathrm{Tr}\,g(\mathbf{k}) \to \infty$ ($K \to 1^+$)",
            ha="center", va="center", fontsize=6.7, color="white",
            bbox=dict(boxstyle="round,pad=0.14", fc="#1e1b4b", ec="#4338ca", lw=0.6))
    ax.text(0.0, -0.56, "Sharp $|\Omega(\mathbf{k})|$ concentration\n(bubbling scenario)",
            ha="center", va="center", fontsize=6.7, color="white")
    ax.text(0.0, -1.19, r"Genus $g(E_\tau)=1$ forbids smooth $K=1$",
            ha="center", va="center", fontsize=6.8, color="#991b1b")

    # Panel (b): |C|=2 Antipodal state locking + 4 dark momenta (vanishing exactly at E_tau[2]!)
    ax = axes[1]
    bg = 0.5 * (np.sin(np.pi * GX / 0.88)**2 + np.sin(np.pi * GY / 0.88)**2)
    cf_b = ax.contourf(GX, GY, bg, levels=levels_norm, cmap=CMAP_PASTEL_BLUE)
    add_panel_cbar(ax, cf_b, r"$\mathrm{Tr}\,g(\mathbf{k})/g_{\max}$")

    pts_2 = [(0.0, 0.0), (-0.88, 0.0), (0.0, -0.88), (-0.88, -0.88)]
    pts_2_img = [(0.88, 0.0), (0.0, 0.88), (0.88, 0.88), (-0.88, 0.88), (0.88, -0.88)]
    for (px, py) in pts_2:
        ax.plot(px, py, "o", ms=5.6, mfc="#0f172a", mec="#f59e0b", mew=1.3, zorder=6)
    for (px, py) in pts_2_img:
        ax.plot(px, py, "o", ms=4.5, mfc="white", mec="#64748b", mew=0.9, zorder=5)

    qx, qy = 0.52, 0.22
    ax.plot([qx, -qx], [qy, -qy], "s", ms=5.2, mfc="#dc2626", mec="white", mew=0.8, zorder=7)
    arr = FancyArrowPatch((-qx, -qy), (qx, qy), connectionstyle="arc3,rad=-0.42",
                          arrowstyle="<->", mutation_scale=9.5, lw=1.2, color="#dc2626", zorder=6)
    ax.add_patch(arr)
    ax.text(0.0, -0.58, r"$|\langle u(\mathbf{q})|u(-\mathbf{q})\rangle|=1$" + "\n(even if $E(\\mathbf{q})\\neq E(-\\mathbf{q})$)",
            ha="center", va="center", fontsize=6.3, color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#f87171", lw=0.6))
    ax.text(0.0, 1.04, r"4 Dark Pts $E_\tau[2]$: $g_{\mu\nu}=\Omega=0$",
            ha="center", va="center", fontsize=6.7, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.14", fc="#fef3c7", ec="#d97706", lw=0.6))
    ax.text(0.0, -1.19, r"$(N-2)$ internal states decouple globally",
            ha="center", va="center", fontsize=6.8, color="#1e3a8a")

    # Panel (c): |C|=3 9 Plucker-Hesse vortices (strictly positive Tr g > 0 everywhere on [0, 1] scale!)
    ax = axes[2]
    bright_bg = 0.68 + 0.30 * np.cos(np.pi * GX / 0.88) * np.cos(np.pi * GY / 0.88)
    cf_c = ax.contourf(GX, GY, bright_bg, levels=levels_norm, cmap=CMAP_PASTEL_GREEN)
    add_panel_cbar(ax, cf_c, r"$\mathrm{Tr}\,g(\mathbf{k})/g_{\max}$")
    thirds = [-0.5867, 0.0, 0.5867]
    for tx in thirds:
        ax.plot([tx, tx], [-0.88, 0.88], ":", lw=0.7, color="#14532d", zorder=5)
        ax.plot([-0.88, 0.88], [tx, tx], ":", lw=0.7, color="#14532d", zorder=5)
    for tx in thirds:
        for ty in thirds:
            ax.plot(tx, ty, "*", ms=7.0, mfc="#6d28d9", mec="white", mew=0.5, zorder=7)
            ax.add_patch(Circle((tx, ty), 0.105, fill=False, edgecolor="#6d28d9", lw=0.8, zorder=6))
    ax.text(0.0, 1.04, r"Everywhere bright: $\mathrm{Tr}\,g(\mathbf{k}) > 0$",
            ha="center", va="center", fontsize=6.7, color="#14532d",
            bbox=dict(boxstyle="round,pad=0.14", fc="#dcfce7", ec="#16a34a", lw=0.6))
    ax.text(0.0, -1.19, r"9 Hesse Vortices ($w=+1$) of $W_+(\mathbf{k})$ at $E_\tau[3]$",
            ha="center", va="center", fontsize=6.8, color="#5b21b6")

    save_all_formats(fig, "fig1_trichotomy")


# =============================================================================
# Fig. 2 (Double-column 7.00 in): |C|=1 Bubbling vs |C|=2 Antipodal Locking & Dark Pts
# =============================================================================
def make_fig2(summary, grids):
    fig, axes = plt.subplots(2, 2, figsize=(7.00, 5.15))
    fig.subplots_adjust(left=0.09, right=0.95, bottom=0.09, top=0.94, wspace=0.34, hspace=0.36)

    k_ext = [-np.pi, np.pi, -np.pi, np.pi]
    ticks = [-np.pi, 0.0, np.pi]
    tick_lbls = [r"$-\pi$", r"$0$", r"$\pi$"]

    # (a) Scaling of max|Omega|/<|Omega|> vs R_cut
    ax = axes[0, 0]
    rcuts = [1, 2, 3, 4]
    c1_peaks = [summary["exp1_bubbling"]["C1"][str(r)]["omega_peak_over_mean"] for r in rcuts]
    c2_peaks = [summary["exp1_bubbling"]["C2"][str(r)]["omega_peak_over_mean"] for r in rcuts]
    c1_K = [summary["exp1_bubbling"]["C1"][str(r)]["K"] for r in rcuts]
    c2_K = [summary["exp1_bubbling"]["C2"][str(r)]["K"] for r in rcuts]

    ax.plot(rcuts, c1_peaks, "o-", lw=1.5, ms=5.2, color="#dc2626",
            label=r"$|C|=1$ (Berry-curvature bubbling)")
    ax.plot(rcuts, c2_peaks, "s--", lw=1.5, ms=4.8, color="#2563eb",
            label=r"$|C|=2$ (Smooth Weierstrass limit)")

    c1_offsets = [(-4, 10), (-15, 8), (-22, 7), (-36, 6)]
    c2_offsets = [(7, 1), (-12, 6), (-12, 6), (-32, 6)]
    for (r, pk, kv), ofs in zip(zip(rcuts, c1_peaks, c1_K), c1_offsets):
        ax.annotate(f"$K={kv:.3f}$", (r, pk), textcoords="offset points",
                    xytext=ofs, fontsize=6.7, color="#991b1b")
    for (r, pk, kv), ofs in zip(zip(rcuts, c2_peaks, c2_K), c2_offsets):
        lbl_k = rf"$K\simeq {kv:.3f}$" if r == 4 else rf"$K={kv:.3f}$"
        ax.annotate(lbl_k, (r, pk), textcoords="offset points",
                    xytext=ofs, fontsize=6.7, color="#1e40af")

    ax.set_xticks(rcuts)
    ax.set_xlim(0.80, 4.25)
    ax.set_ylim(-8, max(c1_peaks) * 1.19)
    ax.set_xlabel(r"Hopping range cutoff $R_{\mathrm{cut}}$")
    ax.set_ylabel(r"Peak ratio $\max_{\mathbf{k}}|\Omega(\mathbf{k})| / \langle|\Omega|\rangle$")
    ax.set_title(r"(a) Variational minimization $K \to |C|$", fontweight="bold")
    ax.grid(True, ls=":", lw=0.5, color="#cbd5e1")
    ax.legend(loc="upper left", frameon=True, framealpha=1.0, edgecolor="#cbd5e1", facecolor="white")

    # (b) |C|=1 Berry-curvature spike at R_cut = 4
    ax = axes[0, 1]
    om_c1 = np.abs(grids["c1_r4_omega"]).T
    im1 = ax.imshow(om_c1, origin="lower", extent=k_ext, cmap="inferno", aspect="equal")
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label(r"$|\Omega(\mathbf{k})|$")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    ax.set_title(r"(b) $|C|=1$ Berry spike ($R_{\mathrm{cut}}=4$)", fontweight="bold")

    # (c) |C|=2, N=3: Antipodal state locking without inversion symmetry P
    ax = axes[1, 0]
    E_grid = grids["c2_n3_r2_E"]
    cl_r2 = grids["c2_n3_r2_cloning"]
    cl_r3 = grids["c2_n3_r3_cloning"]
    M = E_grid.shape[0]
    k_1d = np.linspace(-np.pi, np.pi, M, endpoint=False)
    diag_E = np.array([E_grid[i, i] for i in range(M)])
    diag_E_neg = np.array([E_grid[(-i) % M, (-i) % M] for i in range(M)])
    diag_cl2 = np.array([cl_r2[i, i] for i in range(M)])
    diag_cl3 = np.array([cl_r3[i, i] for i in range(M)])

    ax2 = ax.twinx()
    l1, = ax.plot(k_1d, diag_E, "-", lw=1.4, color="#334155", label=r"$E_1(q,q)$")
    l2, = ax.plot(k_1d, diag_E_neg, "--", lw=1.2, color="#94a3b8", label=r"$E_1(-q,-q)$")
    l3, = ax2.plot(k_1d, diag_cl2, "-", lw=1.6, color="#dc2626",
                   label=r"Lock ($R_{\mathrm{cut}}=2$)")
    l4, = ax2.plot(k_1d, diag_cl3, ":", lw=1.6, color="#6d28d9",
                   label=r"Lock ($R_{\mathrm{cut}}=3$)")

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_xlabel(r"Momentum cut $q$ along $(q, q)$")
    ax.set_ylabel(r"Band energy $E_1(\mathbf{q})$", color="#334155")
    ax.set_ylim(-3.83, -2.03)
    ax2.set_ylabel(r"Antipodal locking $|\langle u(\mathbf{q})|u(-\mathbf{q})\rangle|$", color="#dc2626")
    ax2.set_ylim(0.80, 1.016)
    ax2.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_title(r"(c) $|C|=2, N=3$: Antipodal locking without $\mathcal{P}$", fontweight="bold")

    # Place two compact mini-legends cleanly inside the left and right lens-shaped openings!
    leg_left = ax.legend(
        [l1, l2], [l1.get_label(), l2.get_label()],
        loc="center", bbox_to_anchor=(0.255, 0.47),
        handlelength=1.4, handletextpad=0.4, borderpad=0.32, labelspacing=0.28,
        fontsize=6.3, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#cbd5e1",
    )
    ax.add_artist(leg_left)
    ax.legend(
        [l3, l4], [l3.get_label(), l4.get_label()],
        loc="center", bbox_to_anchor=(0.745, 0.47),
        handlelength=1.4, handletextpad=0.4, borderpad=0.32, labelspacing=0.28,
        fontsize=6.3, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#fca5a5",
    )
    ax.grid(True, ls=":", lw=0.5, color="#cbd5e1")

    # (d) |C|=2, N=3 (R_cut = 2): 4 quantized dark momenta at E_tau[2]
    ax = axes[1, 1]
    trg_c2 = grids["c2_n3_r2_trg"].T
    im2 = ax.imshow(trg_c2, origin="lower", extent=k_ext, cmap="viridis", aspect="equal", vmin=0.0)
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label(r"$\mathrm{Tr}\,g(\mathbf{k})$")
    dark_coords = [(0, 0), (-np.pi, 0), (0, -np.pi), (-np.pi, -np.pi),
                   (np.pi, 0), (0, np.pi), (np.pi, np.pi), (-np.pi, np.pi), (np.pi, -np.pi)]
    for dx, dy in dark_coords:
        ax.plot(dx, dy, "o", ms=5.2, mfc="white", mec="#dc2626", mew=1.2, clip_on=False)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    ax.set_title(r"(d) $|C|=2$: 4 Quasi-Dark Minima ($R_{\mathrm{cut}}=2$)", fontweight="bold")

    save_all_formats(fig, "fig2_bubbling_cloning")


# =============================================================================
# Fig. 3 (Single-column 3.375 in, vertical 2-panel or side-by-side):
#   Wait: Vertical 2-panel at 3.375 in gives huge 2.4 in wide heatmaps with 8.5 pt labels!
#   Let's check word count: width 3.375, height 5.50 => aspect 0.614 => 150/0.614 + 20 = 264 words!
#   Total fig words = 237 + 426 + 264 = 927 words (still 2,800+ words left for text!).
#   Even better: let's compare 1x2 double-column vs 2x1 single-column: 2x1 single-column
#   is authentic PRL style and gives super legible ticks (-2pi/3, 0, 2pi/3)!
# =============================================================================
def make_fig3(summary, grids):
    fig, axes = plt.subplots(2, 1, figsize=(3.375, 5.45))
    fig.subplots_adjust(left=0.16, right=0.86, bottom=0.08, top=0.94, hspace=0.32)

    k_ext = [-np.pi, np.pi, -np.pi, np.pi]
    ticks = [-np.pi, -2*np.pi/3, 0.0, 2*np.pi/3, np.pi]
    tick_lbls = [r"$-\pi$", r"$-\frac{2\pi}{3}$", r"$0$", r"$\frac{2\pi}{3}$", r"$\pi$"]

    # (a) Linear optical metric Tr g(k) at R_cut = 2
    ax = axes[0]
    trg_c3 = grids["c3_r2_trg"].T
    im0 = ax.imshow(trg_c3, origin="lower", extent=k_ext, cmap="YlGnBu", aspect="equal", vmin=0.0)
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)
    cb0.set_label(r"Linear metric $\mathrm{Tr}\,g(\mathbf{k})$")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    min_g = summary["exp3_c3_hesse"]["R2"]["tr_g_min"]
    K_val = summary["exp3_c3_hesse"]["R2"]["K"]
    ax.set_title(rf"(a) $|C|=3$ ($R_{{\mathrm{{cut}}}}=2$): $\min \mathrm{{Tr}}\,g = {min_g:.2f} > 0$",
                 fontsize=8.3, fontweight="bold")
    ax.text(0.0, -2.55, rf"$K = {K_val:.3f}$ (everywhere bright)",
            ha="center", va="center", fontsize=7.4, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#64748b", lw=0.6))

    # (b) Chiral Wronskian |W_+(k)| + 9 Plucker-Hesse vortices
    ax = axes[1]
    W_abs = grids["c3_r2_Wabs"].T
    W_plot = np.log10(W_abs / np.max(W_abs) + 1e-4)
    im1 = ax.imshow(W_plot, origin="lower", extent=k_ext, cmap="magma", aspect="equal", vmin=-3.5, vmax=0.0)
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label(r"$\log_{10}(|W_+(\mathbf{k})| / W_{\max})$")

    for t_val in [-2*np.pi/3, 0.0, 2*np.pi/3]:
        ax.axvline(t_val, ls=":", lw=0.65, color="#67e8f9")
        ax.axhline(t_val, ls=":", lw=0.65, color="#67e8f9")

    vort_coords = summary["exp3_c3_hesse"]["R2"]["vortex_coords"]
    for i, (vx, vy, qv) in enumerate(vort_coords):
        lbl = r"Vortex ($w=+1$)" if i == 0 else None
        ax.plot(vx, vy, "o", ms=5.5, mfc="none", mec="#22d3ee", mew=1.4, label=lbl)

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    n_pos = summary["exp3_c3_hesse"]["R2"]["n_pos_vortices"]
    n_neg = summary["exp3_c3_hesse"]["R2"]["n_neg_vortices"]
    ax.set_title(rf"(b) Chiral Wronskian: {n_pos} Hesse Vortices ($n_-={n_neg}$)",
                 fontsize=8.3, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, facecolor="white", edgecolor="#64748b", fontsize=7.0)

    save_all_formats(fig, "fig3_hesse_vortices")


# =============================================================================
# Fig. S1 (Supplemental Material, 7.00 in): Point-Group-Symmetry-Broken
#   Oblique Modulus tau = 0.28 + 0.92i & Non-Zero Picard Shift S_0 != 0
# =============================================================================
def make_figS1(summary, grids):
    fig, axes = plt.subplots(1, 2, figsize=(7.00, 3.05))
    fig.subplots_adjust(left=0.08, right=0.95, bottom=0.14, top=0.88, wspace=0.34)

    k_ext = [-np.pi, np.pi, -np.pi, np.pi]
    ticks = [-np.pi, -2*np.pi/3, 0.0, 2*np.pi/3, np.pi]
    tick_lbls = [r"$-\pi$", r"$-\frac{2\pi}{3}$", r"$0$", r"$\frac{2\pi}{3}$", r"$\pi$"]

    ob = summary["exp4_oblique_tau"]

    # (a) Anisotropic sheared metric Tr_h g(k) at tau = 0.28 + 0.92i (broken C_4 and mirrors!)
    ax = axes[0]
    trhg = grids["ob_r2_trhg"].T
    im0 = ax.imshow(trhg, origin="lower", extent=k_ext, cmap="YlGnBu", aspect="equal", vmin=0.0)
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)
    cb0.set_label(r"Kähler trace $\mathrm{Tr}_h\,g(\mathbf{k})$")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    t_re, t_im = ob["tau_extracted_mean"]
    ax.set_title(rf"(a) Sheared $\tau = 0.28+0.92i$ ($R_{{\mathrm{{cut}}}}=2$): $\min\mathrm{{Tr}}_h g={ob['tr_h_g_min']:.2f}$",
                 fontsize=8.1, fontweight="bold")
    ax.text(0.0, -2.56, rf"Extracted $\langle\tau(\mathbf{{k}})\rangle = {t_re:.2f} + {t_im:.2f}i$, $K_\tau = {ob['K_tau_metric']:.3f}$",
            ha="center", va="center", fontsize=7.0, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#64748b", lw=0.6))

    # (b) 9 Hesse vortices shifted away from all high-symmetry points by Picard invariant S_0!
    ax = axes[1]
    W_abs = grids["ob_r2_Wabs"].T
    W_plot = np.log10(W_abs / np.max(W_abs) + 1e-4)
    im1 = ax.imshow(W_plot, origin="lower", extent=k_ext, cmap="magma", aspect="equal", vmin=-3.5, vmax=0.0)
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label(r"$\log_{10}(|W_+(\mathbf{k})| / W_{\max})$")

    for i, (px, py) in enumerate(ob["abel_predicted_coords"]):
        lbl_p = r"Abel pred. $\mathbf{k}_0 + E_\tau[3]$" if i == 0 else None
        ax.plot(px, py, "+", ms=7.2, mec="#fde047", mew=1.3, label=lbl_p, zorder=6)

    for i, (vx, vy, qv) in enumerate(ob["vortex_coords"]):
        lbl_v = r"Detected vortex ($w=+1$)" if i == 0 else None
        ax.plot(vx, vy, "o", ms=5.8, mfc="none", mec="#22d3ee", mew=1.3, label=lbl_v, zorder=7)

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    ax.set_title(rf"(b) Picard-shifted Hesse lattice: $n_+={ob['n_pos_vortices']}, n_-={ob['n_neg_vortices']}$",
                 fontsize=8.1, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, facecolor="white", edgecolor="#64748b", fontsize=6.7)

    save_all_formats(fig, "figS1_oblique_moduli")


# =============================================================================
# Fig. S2 (Supplemental Material, 7.00 in): General Complete-System d^2 Torsion
#   Vortex Law (d = r = 4 Short-Range Quartic Simulation + d = 2, 3, 4, 5 Grids)
# =============================================================================
def make_figS2(summary, grids):
    fig = plt.figure(figsize=(7.00, 3.20))
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.05], left=0.07, right=0.98, bottom=0.14, top=0.88, wspace=0.30)

    # (a) Short-range N=4, C=+4 tight-binding elliptic quartic (R_cut = 2): 16 W_4 vortices
    ax = fig.add_subplot(gs_outer[0, 0])
    k_ext = [-np.pi, np.pi, -np.pi, np.pi]
    ticks = [-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi]
    tick_lbls = [r"$-\pi$", r"$-\frac{\pi}{2}$", r"$0$", r"$\frac{\pi}{2}$", r"$\pi$"]

    c4_r2 = summary["exp5_c4_quartic"]["R2"]
    W4_abs = grids["c4_r2_Wabs"].T
    W4_plot = np.log10(W4_abs / np.max(W4_abs) + 1e-4)
    im = ax.imshow(W4_plot, origin="lower", extent=k_ext, cmap="magma", aspect="equal", vmin=-3.5, vmax=0.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$\log_{10}(|W_4(\mathbf{k})| / W_{4,\max})$")

    for t_val in [-0.75 * np.pi, -0.25 * np.pi, 0.25 * np.pi, 0.75 * np.pi]:
        ax.axvline(t_val, ls=":", lw=0.6, color="#67e8f9")
        ax.axhline(t_val, ls=":", lw=0.6, color="#67e8f9")

    for i, (vx, vy, qv) in enumerate(c4_r2["vortex_coords"]):
        lbl = r"$R_{\mathrm{cut}}=2$ vortex ($w=+1$)" if i == 0 else None
        ax.plot(vx, vy, "o", ms=5.0, mfc="none", mec="#22d3ee", mew=1.3, label=lbl)

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_lbls)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    ax.set_title(
        rf"(a) $C=+4, N=4$ ($R_{{\mathrm{{cut}}}}=2, K={c4_r2['K']:.2f}$): "
        rf"$n_+={c4_r2['n_pos_vortices']}, n_-={c4_r2['n_neg_vortices']}$",
        fontsize=8.0, fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True, framealpha=1.0, facecolor="white", edgecolor="#64748b", fontsize=6.6)

    # (b) Analytical complete-system d^2 torsion grids p_0 + E_tau[d] for d = r = 2, 3, 4, 5
    gs_right = gs_outer[0, 1].subgridspec(2, 2, wspace=0.26, hspace=0.44)
    fig.text(0.745, 0.935, r"(b) Complete-system torsion law $p_0 + E_\tau[d]$ ($r=d \Rightarrow d^2$ vortices)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")

    colors_d = {2: "#2563eb", 3: "#7c3aed", 4: "#0f766e", 5: "#b45309"}
    for idx_d, d in enumerate([2, 3, 4, 5]):
        ax_d = fig.add_subplot(gs_right[idx_d // 2, idx_d % 2])
        x_m, y_m = np.meshgrid(np.arange(d) / d, np.arange(d) / d)
        x_m = x_m - np.mean(x_m)
        y_m = y_m - np.mean(y_m)
        ms_d = 4.6 if d <= 3 else (3.8 if d == 4 else 3.2)
        ax_d.plot(x_m.ravel(), y_m.ravel(), "o", ms=ms_d, mfc=colors_d[d], mec="white", mew=0.45, zorder=4)
        ax_d.set_xlim(-0.5, 0.5)
        ax_d.set_ylim(-0.5, 0.5)
        ax_d.set_aspect("equal")
        ax_d.set_xticks([-0.5, 0.0, 0.5])
        ax_d.set_yticks([-0.5, 0.0, 0.5])
        ax_d.set_xticklabels(["-0.5", "0", "0.5"], fontsize=6.6)
        if idx_d % 2 == 0:
            ax_d.set_yticklabels(["-0.5", "0", "0.5"], fontsize=6.6)
            ax_d.set_ylabel(r"$k_y / 2\pi$", fontsize=7.0, labelpad=1.5)
        else:
            ax_d.set_yticklabels([])
        if idx_d // 2 == 1:
            ax_d.set_xlabel(r"$k_x / 2\pi$", fontsize=7.0, labelpad=1.5)
        ax_d.set_title(rf"$d=r={d}$: ${d*d}$ zeros", fontsize=7.4, pad=2.5, color="#1e293b")
        ax_d.grid(True, ls=":", lw=0.5, color="#cbd5e1", zorder=0)
        ax_d.tick_params(length=2.0, pad=1.5)

    save_all_formats(fig, "figS2_general_torsion")


if __name__ == "__main__":
    with open(os.path.join(OUT_DIR, "simulation_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    grids = np.load(os.path.join(OUT_DIR, "simulation_grids.npz"))

    make_fig1()
    make_fig2(summary, grids)
    make_fig3(summary, grids)
    make_figS1(summary, grids)
    make_figS2(summary, grids)
    print("All PRL EPS and arXiv PDF figures generated successfully!")
