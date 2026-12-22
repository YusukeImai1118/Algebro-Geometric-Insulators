"""
Numerical verification and benchmark data generation for:
"Algebro-Geometric Insulators: Riemann-Roch Trichotomy, Antipodal State Locking,
and Plucker-Hesse Vortices in Bloch Bands"

Verifies all three algebro-geometric regimes in short-range single-site
tight-binding models on a 2D Bravais lattice (Brillouin-zone elliptic curve E_tau):
  1. |C| = 1 (N = 2): Metric blow-up and Berry-curvature bubbling concentration upon
     minimizing quantum weight K -> 1+ across hopping cutoffs R_cut = 1, 2, 3, 4.
  2. |C| = 2 (N = 3, explicitly inversion-broken): Global (N-2)-state orbital collapse,
     antipodal Bloch-state locking |<u(k0+q)|u(k0-q)>| -> 1 across the entire BZ,
     and 4 optical dark momenta (g = Omega = 0) at E_tau[2].
  3. |C| = 3 (N = 3, short-range R_cut = 2 tight-binding truncation): Everywhere-bright
     quantum metric Tr(g) > 0, coexisting with (n_+, n_-) = (9, 0) Plucker-Hesse vortices
     of the gauge-covariant chiral Wronskian W_+(k) near the E_tau[3] torsion coset,
     Atiyah rank-2 bundle subband-splitting spread penalty at 2/3 filling, and
     point-group symmetry-breaking verification at oblique modulus tau = 0.28 + 0.92i.
"""

import json
import os
import numpy as np
from scipy.optimize import minimize

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# 1. Jacobi theta_1 and exact periodic holomorphic projectors on E_tau
# =============================================================================
def jacobi_theta1(z, tau, n_max=12):
    """Jacobi theta_1(z | tau) where z has periods 1 and tau."""
    q = np.exp(1j * np.pi * tau)
    res = np.zeros_like(z, dtype=np.complex128)
    for n in range(n_max):
        sign = (-1) ** n
        coeff = sign * (q ** ((n + 0.5) ** 2))
        res += coeff * np.sin((2 * n + 1) * np.pi * z)
    return 2.0 * res


def build_holomorphic_projector(kx_grid, ky_grid, tau, zeros_list):
    """
    Build exact periodic rank-1 projector P(k) = |s(z)><s(z)| / ||s(z)||^2
    on T^2 = [-pi, pi)^2 with z = (kx + tau * ky) / (2 * pi).
    zeros_list: list of N lists, each of length d = |C|, with identical sum mod (1, tau).
    """
    z = (kx_grid + tau * ky_grid) / (2.0 * np.pi)
    N = len(zeros_list)
    s_vecs = np.zeros(z.shape + (N,), dtype=np.complex128)
    for alpha, z_zeros in enumerate(zeros_list):
        prod = np.ones_like(z, dtype=np.complex128)
        for a_m in z_zeros:
            prod *= jacobi_theta1(z - a_m, tau)
        s_vecs[..., alpha] = prod
    norm_sq = np.sum(np.abs(s_vecs) ** 2, axis=-1, keepdims=True)
    u = s_vecs / np.sqrt(norm_sq)
    # For |u(z)> = s(z) / ||s(z)|| holomorphic in z, (1 - P) d_{zbar} |u> = 0,
    # corresponding to positive Chern number C = +d > 0 under our standard convention
    # A_mu = -i <u|d_{k_mu} u>, Omega = d_{kx} A_y - d_{ky} A_x = -i Tr(P [d_{kx} P, d_{ky} P]).
    P = np.einsum("...a,...b->...ab", u, np.conj(u))
    return P, u


def truncate_hamiltonian_fourier(H_k, R_cut):
    """
    Truncate an N x N Bloch Hamiltonian H_k on an M x M uniform grid [-pi, pi)^2
    to real-space hopping range |R_x| <= R_cut and |R_y| <= R_cut.
    Note: H_k is indexed [ix, iy, a, b] on k_m = -pi + 2*pi*m/M.
    """
    M = H_k.shape[0]
    # Shift phase or use standard FFT on [0, 2*pi): since H(k) is 2*pi-periodic,
    # FFT of shifted array works cleanly via ifftshift/fftshift, or direct Fourier modes!
    # Even simpler: H(k) = sum_{Rx, Ry} H_R exp(i (kx Rx + ky Ry)).
    k_1d = np.linspace(-np.pi, np.pi, M, endpoint=False)
    H_trunc = np.zeros_like(H_k, dtype=np.complex128)
    exp_x = {R: np.exp(1j * k_1d * R) for R in range(-R_cut, R_cut + 1)}
    exp_y = {R: np.exp(1j * k_1d * R) for R in range(-R_cut, R_cut + 1)}
    for Rx in range(-R_cut, R_cut + 1):
        for Ry in range(-R_cut, R_cut + 1):
            phase_neg = np.outer(np.conj(exp_x[Rx]), np.conj(exp_y[Ry]))[:, :, None, None]
            H_R = np.mean(H_k * phase_neg, axis=(0, 1))
            phase_pos = np.outer(exp_x[Rx], exp_y[Ry])[:, :, None, None]
            H_trunc += phase_pos * H_R[None, None, :, :]
    # Enforce exact Hermiticity
    H_trunc = 0.5 * (H_trunc + np.swapaxes(np.conj(H_trunc), -1, -2))
    return H_trunc


# =============================================================================
# 2. Gauge-invariant quantum geometry (metric g, Berry curvature Omega, Chern C)
# =============================================================================
def compute_band_geometry(H_k, band_idx=0):
    """
    Compute lowest band energies, eigenvectors, quantum metric g_{mu,nu}(k),
    Berry curvature Omega(k), quantum weight K, and FHS Chern number C
    on a periodic M x M grid [-pi, pi)^2.
    Uses central finite differences of gauge-invariant projectors P = |u><u|:
      g_{mu,nu} = (1/2) Re Tr(d_mu P d_nu P)
      Omega_{xy} = -i Tr(P [d_x P, d_y P]) = 2 Im <d_x u | (1 - P) | d_y u>
    """
    M = H_k.shape[0]
    dk = 2.0 * np.pi / M
    evals, evecs = np.linalg.eigh(H_k)
    E_band = evals[..., band_idx]
    u = evecs[..., :, band_idx]
    P = np.einsum("...a,...b->...ab", u, np.conj(u))

    # 4th-order accurate periodic central finite differences for P(k)
    def diff_axis(arr, axis):
        p1 = np.roll(arr, -1, axis=axis)
        m1 = np.roll(arr, 1, axis=axis)
        p2 = np.roll(arr, -2, axis=axis)
        m2 = np.roll(arr, 2, axis=axis)
        return (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * dk)

    Px = diff_axis(P, 0)
    Py = diff_axis(P, 1)

    g_xx = 0.5 * np.real(np.einsum("...ab,...ba->...", Px, Px))
    g_yy = 0.5 * np.real(np.einsum("...ab,...ba->...", Py, Py))
    g_xy = 0.5 * np.real(np.einsum("...ab,...ba->...", Px, Py))
    tr_g = g_xx + g_yy

    comm = np.einsum("...bc,...cd->...bd", Px, Py) - np.einsum("...bc,...cd->...bd", Py, Px)
    Omega = np.real(-1j * np.einsum("...ab,...ba->...", P, comm))

    # Quantum weight K = (1 / 2pi) \int Tr(g) d^2k
    d2k = dk * dk
    K = float(np.sum(tr_g) * d2k / (2.0 * np.pi))
    trace_defect = float(np.sum(tr_g - np.abs(Omega)) * d2k / (2.0 * np.pi))

    # Fukui-Hatsugai-Suzuki exact lattice Chern number
    ux = np.roll(u, -1, axis=0)
    uy = np.roll(u, -1, axis=1)
    uxy = np.roll(ux, -1, axis=1)

    U_x = np.sum(np.conj(u) * ux, axis=-1)
    U_y = np.sum(np.conj(u) * uy, axis=-1)
    U_x_top = np.sum(np.conj(uy) * uxy, axis=-1)
    U_y_right = np.sum(np.conj(ux) * uxy, axis=-1)

    plaq = U_x * U_y_right * np.conj(U_x_top) * np.conj(U_y)
    F_plaq = np.angle(plaq)
    chern = float(np.sum(F_plaq) / (2.0 * np.pi))

    return {
        "E": E_band,
        "evals": evals,
        "u": u,
        "P": P,
        "g_xx": g_xx,
        "g_yy": g_yy,
        "g_xy": g_xy,
        "tr_g": tr_g,
        "Omega": Omega,
        "K": K,
        "trace_defect": trace_defect,
        "chern": round(chern),
        "chern_raw": chern,
    }


# =============================================================================
# 3. Experiment 1: |C| = 1 Sacks-Uhlenbeck Berry-Curvature Bubbling (N = 2)
#    vs |C| = 2 Smooth Convergence (N = 2)
# =============================================================================
def run_bubbling_optimization(M=48, R_cuts=(1, 2, 3, 4)):
    """
    Variationally minimize quantum weight K = (1/2pi) \int Tr(g) d^2k
    for a 2-band tight-binding Hamiltonian H(k) = d(k) . sigma
    with hopping cutoff |Rx|, |Ry| <= R_cut, comparing |C| = 1 and |C| = 2!
    For d(k) = n(k) |d(k)| with unit vector n = d / |d| on S^2:
      Tr(g) = (1/4) (|dn/dkx|^2 + |dn/dky|^2)
      Omega = -(1/2) n . (dn/dkx x dn/dky)
    """
    k_1d = np.linspace(-np.pi, np.pi, M, endpoint=False)
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")
    dk = 2.0 * np.pi / M
    d2k = dk * dk

    results = {"C1": {}, "C2": {}}

    for sector in ("C1", "C2"):
        prev_hops = {}
        for R_cut in R_cuts:
            # Enumerate independent hopping pairs (Rx, Ry) with lexicographic order >= (0, 0)
            modes = []
            for Rx in range(-R_cut, R_cut + 1):
                for Ry in range(-R_cut, R_cut + 1):
                    if (Rx > 0) or (Rx == 0 and Ry >= 0):
                        modes.append((Rx, Ry))

            cos_basis = np.array([np.cos(kx * Rx + ky * Ry) for (Rx, Ry) in modes])
            sin_basis = np.array([np.sin(kx * Rx + ky * Ry) for (Rx, Ry) in modes])
            is_zero = np.array([(Rx == 0 and Ry == 0) for (Rx, Ry) in modes])

            # Pack real parameters: for each component a in {0, 1, 2}, cosine coeffs for all modes
            # and sine coeffs for non-(0,0) modes.
            n_modes = len(modes)
            non_zero_idx = np.where(~is_zero)[0]
            n_per_comp = n_modes + len(non_zero_idx)

            x0 = np.zeros(3 * n_per_comp)

            def set_init_coeff(comp, Rx, Ry, cos_val=0.0, sin_val=0.0):
                idx = modes.index((Rx, Ry))
                base = comp * n_per_comp
                x0[base + idx] = cos_val
                if not (Rx == 0 and Ry == 0):
                    s_pos = int(np.where(non_zero_idx == idx)[0][0])
                    x0[base + n_modes + s_pos] = sin_val

            if not prev_hops:
                if sector == "C1":
                    # Standard QWZ: dx = sin kx, dy = sin ky, dz = 1.2 - cos kx - cos ky
                    set_init_coeff(0, 1, 0, sin_val=1.0)
                    set_init_coeff(1, 0, 1, sin_val=1.0)
                    set_init_coeff(2, 0, 0, cos_val=1.2)
                    set_init_coeff(2, 1, 0, cos_val=-1.0)
                    set_init_coeff(2, 0, 1, cos_val=-1.0)
                else:
                    # Compact |C| = 2 initial seed within R_cut = 1 (nearest + next-nearest neighbors):
                    # dx = 2 sin(kx) sin(ky) = cos(kx - ky) - cos(kx + ky),
                    # dy = cos(kx) - cos(ky), dz = 0.85 (cos(kx) + cos(ky)).
                    set_init_coeff(0, 1, -1, cos_val=1.0)
                    set_init_coeff(0, 1, 1, cos_val=-1.0)
                    set_init_coeff(1, 1, 0, cos_val=1.0)
                    set_init_coeff(1, 0, 1, cos_val=-1.0)
                    set_init_coeff(2, 1, 0, cos_val=0.85)
                    set_init_coeff(2, 0, 1, cos_val=0.85)
            else:
                for (comp, Rx, Ry), (cv, sv) in prev_hops.items():
                    set_init_coeff(comp, Rx, Ry, cos_val=cv, sin_val=sv)

            basis_all = np.concatenate([cos_basis, sin_basis[non_zero_idx]], axis=0)  # (n_per_comp, M, M)

            def diff_x(arr):
                return (-np.roll(arr, -2, axis=-2) + 8.0 * np.roll(arr, -1, axis=-2)
                        - 8.0 * np.roll(arr, 1, axis=-2) + np.roll(arr, 2, axis=-2)) / (12.0 * dk)

            def diff_y(arr):
                return (-np.roll(arr, -2, axis=-1) + 8.0 * np.roll(arr, -1, axis=-1)
                        - 8.0 * np.roll(arr, 1, axis=-1) + np.roll(arr, 2, axis=-1)) / (12.0 * dk)

            def unpack_d(params):
                p_mat = params.reshape(3, n_per_comp)
                return np.tensordot(p_mat, basis_all, axes=(1, 0))

            target_deg = 1 if sector == "C1" else 2

            def lattice_degree_abs(nv):
                n00 = nv
                n10 = np.roll(nv, -1, axis=1)
                n01 = np.roll(nv, -1, axis=2)
                n11 = np.roll(n10, -1, axis=2)

                def tri_angle(a, b, c):
                    cross_bc = np.cross(b, c, axis=0)
                    num = np.sum(a * cross_bc, axis=0)
                    den = 1.0 + np.sum(a * b, axis=0) + np.sum(b * c, axis=0) + np.sum(c * a, axis=0)
                    return 2.0 * np.arctan2(num, den)

                ang1 = tri_angle(n00, n10, n11)
                ang2 = tri_angle(n00, n11, n01)
                max_tri = float(max(np.max(np.abs(ang1)), np.max(np.abs(ang2))))
                deg = abs(int(np.round(np.sum(ang1 + ang2) / (4.0 * np.pi))))
                return deg, max_tri

            def loss_and_grad(params):
                d_vec = unpack_d(params)  # (3, M, M)
                norm2 = np.sum(d_vec ** 2, axis=0) + 1e-14
                norm = np.sqrt(norm2)
                n_vec = d_vec / norm[None, :, :]

                # Smooth logarithmic barrier keeping gap_ratio > g_floor AND Berg-Luscher topological lock!
                N_pts = float(M * M)
                rms_d = float(np.sqrt(np.mean(norm2)))
                gap_ratio = norm / rms_d
                g_floor = 0.22
                margin = gap_ratio - g_floor
                if np.any(margin <= 1e-7):
                    return 1e9, np.zeros_like(params)

                deg_cur, max_tri = lattice_degree_abs(n_vec)
                if deg_cur != target_deg or max_tri > 2.4:
                    return 1e9, np.zeros_like(params)

                nx = diff_x(n_vec)
                ny = diff_y(n_vec)

                tr_g = 0.25 * np.sum(nx ** 2 + ny ** 2, axis=0)
                pref_K = d2k / (2.0 * np.pi)
                K_val = float(np.sum(tr_g) * pref_K)

                # Analytical gradient of K wrt n_vec (using skew-adjointness D^T = -D)
                grad_n = -0.5 * pref_K * (diff_x(nx) + diff_y(ny))

                # Project onto tangent space of S^2: d(n_a)/d(d_b) = (delta_ab - n_a n_b) / norm
                n_dot_gn = np.sum(n_vec * grad_n, axis=0, keepdims=True)
                grad_d = (grad_n - n_vec * n_dot_gn) / norm[None, :, :]

                mu_bar = 2e-4
                gap_pen = float(-mu_bar * np.sum(np.log(margin)))
                dpen_dgr = -mu_bar / margin
                dL_dnorm = dpen_dgr / rms_d - np.sum(dpen_dgr * norm) / (N_pts * (rms_d ** 3)) * norm
                scale_pen = 0.5 * (rms_d - 1.0) ** 2
                dL_dnorm += 1.0 * (rms_d - 1.0) * norm / (N_pts * rms_d)

                grad_d += dL_dnorm[None, :, :] * n_vec
                grad_params = np.tensordot(grad_d, basis_all, axes=([1, 2], [1, 2])).reshape(-1)
                return float(K_val + gap_pen + scale_pen), grad_params

            res = minimize(loss_and_grad, x0, method="L-BFGS-B", jac=True, options={"maxiter": 600, "ftol": 1e-13, "gtol": 1e-9})

            # Evaluate optimized trigonometric polynomial on a fine M_eval=160 grid so sharp spikes
            # have zero finite-difference underestimation of K >= |C|!
            M_eval = 160
            k_ev = np.linspace(-np.pi, np.pi, M_eval, endpoint=False)
            kx_ev, ky_ev = np.meshgrid(k_ev, k_ev, indexing="ij")
            cos_ev = np.array([np.cos(kx_ev * Rx + ky_ev * Ry) for (Rx, Ry) in modes])
            sin_ev = np.array([np.sin(kx_ev * Rx + ky_ev * Ry) for (Rx, Ry) in modes])
            basis_ev = np.concatenate([cos_ev, sin_ev[non_zero_idx]], axis=0)
            d_opt = np.tensordot(res.x.reshape(3, n_per_comp), basis_ev, axes=(1, 0))

            H_opt = np.zeros((M_eval, M_eval, 2, 2), dtype=np.complex128)
            H_opt[..., 0, 0] = d_opt[2]
            H_opt[..., 1, 1] = -d_opt[2]
            H_opt[..., 0, 1] = d_opt[0] - 1j * d_opt[1]
            H_opt[..., 1, 0] = d_opt[0] + 1j * d_opt[1]

            geom = compute_band_geometry(H_opt, band_idx=0)
            omega_abs = np.abs(geom["Omega"])
            omega_mean = np.mean(omega_abs)
            peak_ratio = float(np.max(omega_abs) / (omega_mean + 1e-15))

            results[sector][R_cut] = {
                "K": geom["K"],
                "trace_defect": geom["trace_defect"],
                "chern": geom["chern"],
                "omega_max": float(np.max(omega_abs)),
                "omega_peak_over_mean": peak_ratio,
                "tr_g_min": float(np.min(geom["tr_g"])),
                "Omega_grid": geom["Omega"],
                "tr_g_grid": geom["tr_g"],
                "u_grid": geom["u"],
            }

            # Save hops for warm-starting next R_cut
            prev_hops = {}
            for comp in range(3):
                base = comp * n_per_comp
                for idx, (Rx, Ry) in enumerate(modes):
                    cv = float(res.x[base + idx])
                    sv = 0.0
                    if not (Rx == 0 and Ry == 0):
                        s_pos = int(np.where(non_zero_idx == idx)[0][0])
                        sv = float(res.x[base + n_modes + s_pos])
                    prev_hops[(comp, Rx, Ry)] = (cv, sv)

            print(
                f"[{sector} R_cut={R_cut}] C={geom['chern']} | K={geom['K']:.5f} | "
                f"defect={geom['trace_defect']:.5f} | max|Omega|/mean={peak_ratio:.2f} | "
                f"min(Tr g)={np.min(geom['tr_g']):.5f}"
            )

    return results


# =============================================================================
# 4. Experiment 2: |C| = 2 in an Explicitly Inversion-Broken N = 3 Model
#    (State Cloning |<u(k0+q)|u(k0-q)>| -> 1, 3rd Orbital Decoupling, 4 Dark Points)
# =============================================================================
def run_c2_three_band_cloning(M=60, tau=1j):
    """
    Construct a 3-band (N = 3) C = +2 model with explicitly broken spatial inversion
    symmetry (asymmetric dispersion E(k) != E(-k)), both in exact ideal form and
    short-range tight-binding truncations R_cut = 1, 2, 3.
    By Riemann-Roch, dim H^0(E_tau, L_2) = 2, so any 3 global sections of L_2 with the
    same divisor sum S_0 automatically span a 2D subspace (rank 2), even after an
    arbitrary SU(3) orbital rotation U_mix and inversion-breaking dispersion h_asym(k).
    """
    k_1d = np.linspace(-np.pi, np.pi, M, endpoint=False)
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")

    # Divisor sum S_0 = 0 (mod 1, tau) sets the Weierstrass involution center at k_0 = (0, 0),
    # placing the 4 dark points at E_tau[2] = {(0,0), (pi,0), (0,pi), (pi,pi)}, while
    # h_asym(k) strongly breaks spatial inversion symmetry E_1(k) != E_1(-k).
    zeros_c2 = [
        [0.17 + 0.08j, -0.17 - 0.08j],
        [0.31 - 0.22j, -0.31 + 0.22j],
        [-0.09 + 0.37j, 0.09 - 0.37j],
    ]
    P_ideal, _ = build_holomorphic_projector(kx, ky, tau, zeros_c2)

    # Rotate by a generic SU(3) unitary so no trivial basis orbital is zero by hand
    rng = np.random.default_rng(42)
    A_rand = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    U_rot, _ = np.linalg.qr(A_rand)
    P_ideal = np.einsum("ab,...bc,dc->...ad", U_rot, P_ideal, np.conj(U_rot))

    # Build explicitly inversion-broken 3-band Hamiltonian:
    # Valence band around E ~ -2 + h_asym(k), Conduction bands 2 & 3 split asymmetrically!
    h_asym = 0.40 * np.sin(kx) + 0.30 * np.sin(ky) + 0.20 * np.sin(kx + ky)
    Q_asym = np.zeros((M, M, 3, 3), dtype=np.complex128)
    Q_asym[..., 0, 0] = 0.35 * np.sin(kx)
    Q_asym[..., 1, 1] = -0.30 * np.sin(ky)
    Q_asym[..., 0, 2] = 0.20 * np.exp(1j * kx)
    Q_asym[..., 2, 0] = 0.20 * np.exp(-1j * kx)

    I3 = np.eye(3)[None, None, :, :]
    P_perp = I3 - P_ideal
    H_full = (
        h_asym[:, :, None, None] * I3
        - 3.0 * P_ideal
        + 1.5 * P_perp
        + np.einsum("...ab,...bc,...cd->...ad", P_perp, Q_asym, P_perp)
    )

    out = {}
    for label, R_cut in [("R1", 1), ("R2", 2), ("R3", 3), ("Exact", None)]:
        H_cur = H_full if R_cut is None else truncate_hamiltonian_fourier(H_full, R_cut)
        geom = compute_band_geometry(H_cur, band_idx=0)
        u = geom["u"]
        E = geom["E"]

        # Test inversion asymmetry of energy E(k) vs E(-k):
        # On grid k_m = -pi + 2*pi*m/M, index of -k_m is (-m) % M!
        idx_neg = (-np.arange(M)) % M
        E_neg = E[idx_neg][:, idx_neg]
        u_neg = u[idx_neg][:, idx_neg]

        energy_asym = float(np.max(np.abs(E - E_neg)) / (np.max(E) - np.min(E) + 1e-12))
        cloning_fidelity = np.abs(np.sum(np.conj(u) * u_neg, axis=-1))

        # BZ-averaged orbital density matrix eigenvalues (3rd eigenvalue -> 0 proves dimensional collapse!)
        rho_avg = np.mean(geom["P"], axis=(0, 1))
        orb_evals = np.sort(np.real(np.linalg.eigvalsh(rho_avg)))[::-1]

        # Values of Tr(g) at the 4 2-torsion points (0,0), (pi,0), (0,pi), (pi,pi):
        # k_m = -pi + 2*pi*m/M => m = M//2 is k=0; m = 0 is k=-pi (equiv pi)!
        i0, ipi = M // 2, 0
        dark_pts_trg = [
            float(geom["tr_g"][i0, i0]),
            float(geom["tr_g"][ipi, i0]),
            float(geom["tr_g"][i0, ipi]),
            float(geom["tr_g"][ipi, ipi]),
        ]

        out[label] = {
            "chern": geom["chern"],
            "K": geom["K"],
            "trace_defect": geom["trace_defect"],
            "energy_asym_ratio": energy_asym,
            "cloning_mean": float(np.mean(cloning_fidelity)),
            "cloning_min": float(np.min(cloning_fidelity)),
            "orbital_density_evals": orb_evals.tolist(),
            "dark_pts_trg": dark_pts_trg,
            "tr_g_max": float(np.max(geom["tr_g"])),
            "E_grid": E,
            "cloning_grid": cloning_fidelity,
            "tr_g_grid": geom["tr_g"],
            "Omega_grid": geom["Omega"],
        }
        print(
            f"[|C|=2 N=3 {label}] C={geom['chern']} | K={geom['K']:.5f} | "
            f"E_asym={energy_asym:.3f} | cloning min/mean={np.min(cloning_fidelity):.5f}/{np.mean(cloning_fidelity):.5f} | "
            f"orb_evals={[round(x, 5) for x in orb_evals]} | max(Tr g)={np.max(geom['tr_g']):.3f} | "
            f"dark Tr(g)={[round(x, 5) for x in dark_pts_trg]}"
        )
    return out


# =============================================================================
# 5. Experiment 3: |C| = 3, N = 3 Short-Range Tight-Binding Model
#    9 Hesse Vortices of Chiral Wronskian W_+(k) + Rank-2 Atiyah Stability
# =============================================================================
def run_c3_hesse_vortices(M=90, tau=1j):
    """
    Note: Choose M divisible by 6 (e.g. M = 90) so both 1/2 and 1/3 torsion points
    are finely resolved!
    Construct N = 3, |C| = 3 holomorphic plane cubic embedding E_tau -> CP^2,
    truncate to short-range tight-binding R_cut = 2, and compute:
      1. Linear quantum metric Tr(g) > 0 everywhere (everywhere optically bright!)
      2. Gauge-invariant chiral Wronskian |W_+(k)| and exact gauge-invariant
         plaquette vortex charges (verifying 9 vortices of charge +1 at G/3 Hesse grid!)
      3. Rank-2 Atiyah bundle A_{2,3} subband splitting geometric frustration!
    """
    k_1d = np.linspace(-np.pi, np.pi, M, endpoint=False)
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")
    dk = 2.0 * np.pi / M

    # 3 linearly independent sections of L_3 (sum of 3 zeros = 0 mod (1, tau) for each!)
    zeros_c3 = [
        [0.0, 0.29 + 0.11j, -0.29 - 0.11j],
        [0.37 - 0.07j, -0.18 + 0.34j, -0.19 - 0.27j],
        [-0.23 + 0.21j, 0.41 + 0.19j, -0.18 - 0.40j],
    ]
    P_ideal, _ = build_holomorphic_projector(kx, ky, tau, zeros_c3)
    I3 = np.eye(3)[None, None, :, :]
    H_ideal = I3 - 2.0 * P_ideal

    out = {}
    for label, R_cut in [("R2", 2), ("R3", 3), ("R4", 4), ("Exact", None)]:
        H_cur = H_ideal if R_cut is None else truncate_hamiltonian_fourier(H_ideal, R_cut)
        geom = compute_band_geometry(H_cur, band_idx=0)
        u = geom["u"]  # shape (M, M, 3)

        # Gauge-covariant finite-difference derivatives along z = (kx + tau * ky) / (2 * pi):
        # Using d_z = 2*pi * (conj(tau) * d_kx - d_ky) / (conj(tau) - tau), we locally
        # parallel-transport neighboring states u(k') to the local U(1) gauge at k via
        # u_aligned(k') = u(k') * exp(-i arg(<u(k) | u(k')>)). Under u(k') -> e^{i theta(k')} u(k'),
        # all aligned neighbors transform with the single phase e^{i theta(k)}, ensuring smooth
        # finite differences without fixing a global gauge, and exact covariance W_+ -> e^{3i theta} W_+.

        def shifted_aligned(dx_steps, dy_steps):
            u_s = np.roll(np.roll(u, -dx_steps, axis=0), -dy_steps, axis=1)
            ov = np.sum(np.conj(u) * u_s, axis=-1, keepdims=True)
            phase = ov / (np.abs(ov) + 1e-15)
            return u_s * np.conj(phase)

        # 4th-order first derivatives d_x u, d_y u in local aligned gauge
        up1x, um1x = shifted_aligned(1, 0), shifted_aligned(-1, 0)
        up2x, um2x = shifted_aligned(2, 0), shifted_aligned(-2, 0)
        up1y, um1y = shifted_aligned(0, 1), shifted_aligned(0, -1)
        up2y, um2y = shifted_aligned(0, 2), shifted_aligned(0, -2)

        ux = (-up2x + 8.0 * up1x - 8.0 * um1x + um2x) / (12.0 * dk)
        uy = (-up2y + 8.0 * up1y - 8.0 * um1y + um2y) / (12.0 * dk)

        # 4th-order second derivatives d_xx u, d_yy u, and mixed d_xy u in local aligned gauge
        uxx = (-up2x + 16.0 * up1x - 30.0 * u + 16.0 * um1x - um2x) / (12.0 * dk * dk)
        uyy = (-up2y + 16.0 * up1y - 30.0 * u + 16.0 * um1y - um2y) / (12.0 * dk * dk)
        uxy = (
            shifted_aligned(1, 1)
            - shifted_aligned(1, -1)
            - shifted_aligned(-1, 1)
            + shifted_aligned(-1, -1)
        ) / (4.0 * dk * dk)

        denom_tau = np.conj(tau) - tau
        c_x = np.conj(tau) / denom_tau
        c_y = -1.0 / denom_tau

        uz = c_x * ux + c_y * uy
        uzz = (c_x ** 2) * uxx + 2.0 * c_x * c_y * uxy + (c_y ** 2) * uyy

        # 3x3 determinant W_+(k) = det([u, uz, uzz])
        mat = np.stack([u, uz, uzz], axis=-1)  # shape (M, M, 3, 3)
        W_plus = np.linalg.det(mat)  # transforms by e^{3 i theta(k)}!

        # Gauge-invariant plaquette winding of W_+(k):
        # W_+(k) is a section of E_1^{(-3)} (transforms as e^{+3 i theta(k)} when u -> e^{i theta} u).
        # Link overlap U_mu(k) = <u(k) | u(k + e_mu)> / |...| transforms as e^{-i theta(k) + i theta(k + e_mu)}.
        # So W_+(k + e_mu) * conj(U_mu(k))^3 * conj(W_+(k)) is 100% GAUGE-INVARIANT!!
        ux_nb = np.roll(u, -1, axis=0)
        uy_nb = np.roll(u, -1, axis=1)
        uxy_nb = np.roll(ux_nb, -1, axis=1)

        def unit_phase(z_arr):
            return z_arr / (np.abs(z_arr) + 1e-18)

        Ux = unit_phase(np.sum(np.conj(u) * ux_nb, axis=-1))
        Uy = unit_phase(np.sum(np.conj(u) * uy_nb, axis=-1))
        Ux_top = unit_phase(np.sum(np.conj(uy_nb) * uxy_nb, axis=-1))
        Uy_right = unit_phase(np.sum(np.conj(ux_nb) * uxy_nb, axis=-1))

        W00 = unit_phase(W_plus)
        W10 = np.roll(W00, -1, axis=0)
        W01 = np.roll(W00, -1, axis=1)
        W11 = np.roll(W10, -1, axis=1)

        # Gauge-invariant covariant phase differences along the 4 edges of each plaquette
        dphi_b = np.angle(np.conj(W00) * W10 * np.conj(Ux) ** 3)
        dphi_r = np.angle(np.conj(W10) * W11 * np.conj(Uy_right) ** 3)
        dphi_t = np.angle(np.conj(W11) * W01 * (Ux_top ** 3))
        dphi_l = np.angle(np.conj(W01) * W00 * (Uy ** 3))

        # Exact lattice Chern-Poincare-Hopf identity:
        # Since W_+ -> e^{+3i theta} W_+ and U_mu -> e^{-i theta_i + i theta_j} U_mu,
        # dphi_e = delta_e(arg W_+) - 3 A_e (mod 2*pi), so sum_{plaq} dphi_e = 2*pi*w_plaq - 3*F_berry.
        # Hence 2*pi*w_plaq = sum_{plaq} dphi_e + 3*F_berry is an EXACT integer to machine precision!
        F_berry = np.angle(Ux * Uy_right * np.conj(Ux_top) * np.conj(Uy))
        vortex_raw = (dphi_b + dphi_r + dphi_t + dphi_l + 3.0 * F_berry) / (2.0 * np.pi)
        max_int_err = float(np.max(np.abs(vortex_raw - np.round(vortex_raw))))
        vortex_charge_grid = np.round(vortex_raw).astype(int)

        pos_vortices = np.argwhere(vortex_charge_grid > 0)
        neg_vortices = np.argwhere(vortex_charge_grid < 0)
        vortex_coords = [
            (float(k_1d[ix] + 0.5 * dk), float(k_1d[iy] + 0.5 * dk), int(vortex_charge_grid[ix, iy]))
            for (ix, iy) in pos_vortices
        ]

        out[label] = {
            "chern": geom["chern"],
            "K": geom["K"],
            "trace_defect": geom["trace_defect"],
            "tr_g_min": float(np.min(geom["tr_g"])),
            "tr_g_max": float(np.max(geom["tr_g"])),
            "n_pos_vortices": int(np.sum(vortex_charge_grid[vortex_charge_grid > 0])),
            "n_neg_vortices": int(np.sum(np.abs(vortex_charge_grid[vortex_charge_grid < 0]))),
            "vortex_coords": vortex_coords,
            "W_abs_grid": np.abs(W_plus),
            "tr_g_grid": geom["tr_g"],
            "Omega_grid": geom["Omega"],
            "vortex_charge_grid": vortex_charge_grid,
        }
        print(
            f"[|C|=3 N=3 {label}] C={geom['chern']} | K={geom['K']:.5f} | "
            f"Tr(g) min/max={np.min(geom['tr_g']):.4f}/{np.max(geom['tr_g']):.4f} | "
            f"Vortices (+)/(-): {out[label]['n_pos_vortices']} / {out[label]['n_neg_vortices']} "
            f"(max_int_err={max_int_err:.2e})"
        )

    # Also test Atiyah A_{2,3} subband splitting frustration in the R_cut = 2 3-band model!
    # At 2/3 filling (upper 2 bands occupied, or flip sign H -> -H so lowest 2 bands have total |C| = 3):
    # Plucker metric of a rank-2 subspace P_12 = I - P_1 equals the metric of P_1!
    # So K_Plucker(P_12) = K(P_1) = 3.00!
    # Now test splitting P_12 into ANY two isolated single bands (sub-band 1 + sub-band 2)
    # by adding a Zeeman/crystal-field perturbation V_split and optimizing V_split to minimize K_sub1 + K_sub2!
    H_r2 = -truncate_hamiltonian_fourier(H_ideal, 2)  # lowest 2 bands now span the rank-2 Atiyah bundle (total C = +3)
    # Parameterize a short-range Hermitian perturbation V(k) inside the 3-band space (small enough not to close the main gap to band 3)
    k_small = np.linspace(-np.pi, np.pi, 36, endpoint=False)
    kxs, kys = np.meshgrid(k_small, k_small, indexing="ij")
    P_id_s, _ = build_holomorphic_projector(kxs, kys, tau, zeros_c3)
    H_base_s = -(np.eye(3)[None, None, :, :] - 2.0 * P_id_s)
    H_base_s = truncate_hamiltonian_fourier(H_base_s, 2)

    # Try 12 random + optimized splitting perturbations lifting the degeneracy of the lowest 2 bands
    # (which have total |C| = 3, so subbands split into e.g. C_1 + C_2 = 3, such as (1, 2) or (0, 3))
    best_splits = {}
    rng = np.random.default_rng(123)
    basis_mats = []
    # Gell-Mann-like 3x3 Hermitian basis x {1, cos kx, sin kx, cos ky, sin ky}
    gm = [
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex),
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / np.sqrt(3),
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex),
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex),
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex),
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=complex),
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex),
        np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex),
    ]
    funcs = [np.ones_like(kxs), np.cos(kxs), np.sin(kxs), np.cos(kys), np.sin(kys)]
    for f in funcs:
        for gmat in gm:
            basis_mats.append(f[:, :, None, None] * gmat[None, None, :, :])
    basis_mats = np.array(basis_mats)  # (40, 36, 36, 3, 3)

    def eval_split(c_vec):
        V = np.tensordot(c_vec, basis_mats, axes=(0, 0))
        H_tot = H_base_s + 0.25 * V / (np.linalg.norm(c_vec) + 1e-8)
        g0 = compute_band_geometry(H_tot, band_idx=0)
        g1 = compute_band_geometry(H_tot, band_idx=1)
        evals = g0["evals"]
        sub_gap = float(np.min(evals[..., 1] - evals[..., 0]))
        main_gap = float(np.min(evals[..., 2] - evals[..., 1]))
        return g0, g1, sub_gap, main_gap

    for trial in range(6):
        c0 = rng.standard_normal(len(basis_mats))

        def split_obj(c_vec):
            g0, g1, sub_gap, main_gap = eval_split(c_vec)
            pen = 100.0 * max(0.0, 0.08 - sub_gap) ** 2 + 100.0 * max(0.0, 0.5 - main_gap) ** 2
            return g0["K"] + g1["K"] + pen

        r_opt = minimize(split_obj, c0, method="Powell", options={"maxiter": 12, "maxfev": 240})
        g0, g1, sub_gap, main_gap = eval_split(r_opt.x)
        if sub_gap > 0.04 and main_gap > 0.4:
            pair = tuple(sorted([g0["chern"], g1["chern"]]))
            K_sum = g0["K"] + g1["K"]
            if pair not in best_splits or K_sum < best_splits[pair]["K_sum"]:
                best_splits[pair] = {
                    "C_pair": [g0["chern"], g1["chern"]],
                    "K_pair": [round(g0["K"], 4), round(g1["K"], 4)],
                    "K_sum": round(K_sum, 4),
                    "topological_bound_sum": abs(g0["chern"]) + abs(g1["chern"]),
                    "excess_defect": round(K_sum - (abs(g0["chern"]) + abs(g1["chern"])), 4),
                    "sub_gap": round(sub_gap, 4),
                }

    out["atiyah_splits"] = {str(k): v for k, v in best_splits.items()}
    print("[Atiyah rank-2 splits from K_Plucker = 3.00]:", json.dumps(out["atiyah_splits"], indent=2))
    return out


# =============================================================================
# 6. Experiment 4 (Supplemental Fig. S1): Oblique Symmetry-Broken Modulus
#    tau = 0.28 + 0.92j & Non-Zero Picard Shift S_0 != 0 at R_cut = 2
# =============================================================================
def run_oblique_modulus_verification(M=90, tau=0.28 + 0.92j):
    """
    Prove that the 9 Plucker-Hesse vortices and everywhere-bright metric at |C|=3, N=3
    do NOT rely on C_4/C_3 crystal symmetry:
    Set oblique emergent complex modulus tau = 0.28 + 0.92i on the square lattice [-pi, pi)^2
    (so g_{xy}/g_{xx} = 0.28 != 0 and sqrt(det g)/g_{xx} = 0.92 != 1, breaking ALL point-group
    symmetries) AND shift the Picard class S_0 = 0.39 + 0.21*tau != 0 so the 9 Hesse vortices
    translate away from all TRIM/high-symmetry momenta to k_0 + E_tau[3]!
    """
    k_1d = np.linspace(-np.pi, np.pi, M, endpoint=False)
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")
    dk = 2.0 * np.pi / M

    # Shift each zero by delta_a = (0.39 + 0.21 * tau) / 3 so sum_{m=1}^3 a_m = S_0 for all 3 sections!
    s0_shift = (0.39 + 0.21 * tau) / 3.0
    base_zeros = [
        [0.0, 0.29 + 0.11j, -0.29 - 0.11j],
        [0.37 - 0.07j, -0.18 + 0.34j, -0.19 - 0.27j],
        [-0.23 + 0.21j, 0.41 + 0.19j, -0.18 - 0.40j],
    ]
    zeros_oblique = [[a + s0_shift for a in row] for row in base_zeros]

    P_ideal, _ = build_holomorphic_projector(kx, ky, tau, zeros_oblique)
    I3 = np.eye(3)[None, None, :, :]
    H_ideal = I3 - 2.0 * P_ideal
    H_r2 = truncate_hamiltonian_fourier(H_ideal, R_cut=2)

    geom = compute_band_geometry(H_r2, band_idx=0)
    u = geom["u"]

    # Extract emergent complex modulus tau_est(k) = (g_xy + i sqrt(max(0, det g))) / g_xx
    det_g = np.maximum(0.0, geom["g_xx"] * geom["g_yy"] - geom["g_xy"] ** 2)
    tau_field = (geom["g_xy"] + 1j * np.sqrt(det_g)) / (geom["g_xx"] + 1e-15)
    tau_mean = complex(np.mean(tau_field))

    def shifted_aligned(dx_steps, dy_steps):
        u_s = np.roll(np.roll(u, -dx_steps, axis=0), -dy_steps, axis=1)
        ov = np.sum(np.conj(u) * u_s, axis=-1, keepdims=True)
        phase = ov / (np.abs(ov) + 1e-15)
        return u_s * np.conj(phase)

    up1x, um1x = shifted_aligned(1, 0), shifted_aligned(-1, 0)
    up2x, um2x = shifted_aligned(2, 0), shifted_aligned(-2, 0)
    up1y, um1y = shifted_aligned(0, 1), shifted_aligned(0, -1)
    up2y, um2y = shifted_aligned(0, 2), shifted_aligned(0, -2)

    ux = (-up2x + 8.0 * up1x - 8.0 * um1x + um2x) / (12.0 * dk)
    uy = (-up2y + 8.0 * up1y - 8.0 * um1y + um2y) / (12.0 * dk)
    uxx = (-up2x + 16.0 * up1x - 30.0 * u + 16.0 * um1x - um2x) / (12.0 * dk * dk)
    uyy = (-up2y + 16.0 * up1y - 30.0 * u + 16.0 * um1y - um2y) / (12.0 * dk * dk)
    uxy = (
        shifted_aligned(1, 1) - shifted_aligned(1, -1) - shifted_aligned(-1, 1) + shifted_aligned(-1, -1)
    ) / (4.0 * dk * dk)

    denom_tau = np.conj(tau) - tau
    c_x = np.conj(tau) / denom_tau
    c_y = -1.0 / denom_tau
    uz = c_x * ux + c_y * uy
    uzz = (c_x ** 2) * uxx + 2.0 * c_x * c_y * uxy + (c_y ** 2) * uyy
    W_plus = np.linalg.det(np.stack([u, uz, uzz], axis=-1))

    def unit_phase(z_arr):
        return z_arr / (np.abs(z_arr) + 1e-18)

    ux_nb = np.roll(u, -1, axis=0)
    uy_nb = np.roll(u, -1, axis=1)
    uxy_nb = np.roll(ux_nb, -1, axis=1)
    Ux = unit_phase(np.sum(np.conj(u) * ux_nb, axis=-1))
    Uy = unit_phase(np.sum(np.conj(u) * uy_nb, axis=-1))
    Ux_top = unit_phase(np.sum(np.conj(uy_nb) * uxy_nb, axis=-1))
    Uy_right = unit_phase(np.sum(np.conj(ux_nb) * uxy_nb, axis=-1))

    W00 = unit_phase(W_plus)
    W10 = np.roll(W00, -1, axis=0)
    W01 = np.roll(W00, -1, axis=1)
    W11 = np.roll(W10, -1, axis=1)

    dphi_b = np.angle(np.conj(W00) * W10 * np.conj(Ux) ** 3)
    dphi_r = np.angle(np.conj(W10) * W11 * np.conj(Uy_right) ** 3)
    dphi_t = np.angle(np.conj(W11) * W01 * (Ux_top ** 3))
    dphi_l = np.angle(np.conj(W01) * W00 * (Uy ** 3))
    F_berry = np.angle(Ux * Uy_right * np.conj(Ux_top) * np.conj(Uy))
    vortex_raw = (dphi_b + dphi_r + dphi_t + dphi_l + 3.0 * F_berry) / (2.0 * np.pi)
    max_int_err_ob = float(np.max(np.abs(vortex_raw - np.round(vortex_raw))))
    vortex_charge_grid = np.round(vortex_raw).astype(int)

    # Directly verify breaking of ALL 15 non-trivial unitary and anti-unitary point-group operations
    # in D_4 x {I, T} on the actual R_cut=2 tight-binding Hamiltonian H_r2(k)!
    # Note: Under any unitary U_g H(k) U_g^dagger = H(R k) or magnetic U_g H^*(k) U_g^dagger = H(-R k),
    # the 2x2 quantum metric tensor transforms strictly as g(s*R k) = R g(k) R^T (basis-independent!),
    # and band energy transforms as E_1(s*R k) = E_1(k).
    g_ten = np.zeros((M, M, 2, 2), dtype=np.float64)
    g_ten[..., 0, 0] = geom["g_xx"]
    g_ten[..., 0, 1] = geom["g_xy"]
    g_ten[..., 1, 0] = geom["g_xy"]
    g_ten[..., 1, 1] = geom["g_yy"]
    g_scale = float(np.max(np.abs(g_ten)))
    E_span = float(np.max(geom["E"]) - np.min(geom["E"]) + 1e-12)

    idx_neg = (-np.arange(M)) % M
    # Generate all 8 matrices R in D_4 acting on grid indices (ix, iy)
    d4_ops = [
        ("E", np.array([[1, 0], [0, 1]], dtype=float), lambda arr: arr),
        ("C4", np.array([[0, -1], [1, 0]], dtype=float), lambda arr: np.swapaxes(arr, 0, 1)[idx_neg, :]),
        ("C2", np.array([[-1, 0], [0, -1]], dtype=float), lambda arr: arr[idx_neg, :][:, idx_neg]),
        ("C4^3", np.array([[0, 1], [-1, 0]], dtype=float), lambda arr: np.swapaxes(arr, 0, 1)[:, idx_neg]),
        ("Mx", np.array([[-1, 0], [0, 1]], dtype=float), lambda arr: arr[idx_neg, :]),
        ("My", np.array([[1, 0], [0, -1]], dtype=float), lambda arr: arr[:, idx_neg]),
        ("Mxy", np.array([[0, 1], [1, 0]], dtype=float), lambda arr: np.swapaxes(arr, 0, 1)),
        ("Mx-y", np.array([[0, -1], [-1, 0]], dtype=float), lambda arr: np.swapaxes(arr, 0, 1)[idx_neg, :][:, idx_neg]),
    ]
    min_qgt_sym_violation = 1e9
    min_spatial_D4_violation = 1e9
    om_scale = float(np.max(np.abs(geom["Omega"])) + 1e-12)
    for name_op, R_mat, perm_fn in d4_ops:
        det_R = float(np.linalg.det(R_mat))
        for t_sign, t_lbl in [(1, ""), (-1, "T*")]:
            if name_op == "E" and t_sign == 1:
                continue
            # Apply spatial R and optional time-reversal k -> -k to complete QGT = (g, Omega)
            g_trans = perm_fn(g_ten)
            om_trans = perm_fn(geom["Omega"])
            if t_sign == -1:
                g_trans = g_trans[idx_neg, :][:, idx_neg]
                om_trans = om_trans[idx_neg, :][:, idx_neg]
            g_rot = np.einsum("ab,...bc,dc->...ad", R_mat, g_ten, R_mat)
            om_rot = (t_sign * det_R) * geom["Omega"]
            m_err = float(np.max(np.abs(g_trans - g_rot)) / g_scale)
            o_err = float(np.max(np.abs(om_trans - om_rot)) / om_scale)
            qgt_err = max(m_err, o_err)
            min_qgt_sym_violation = min(min_qgt_sym_violation, qgt_err)
            if t_sign == 1:
                min_spatial_D4_violation = min(min_spatial_D4_violation, qgt_err)

    pos_vortices = np.argwhere(vortex_charge_grid > 0)
    vortex_coords = [
        (float(k_1d[ix] + 0.5 * dk), float(k_1d[iy] + 0.5 * dk), int(vortex_charge_grid[ix, iy]))
        for (ix, iy) in pos_vortices
    ]

    # Theoretical Abel-theorem Hesse coordinates: 3 z_flex = 3 * s0_shift mod (1, tau)
    # => z_flex = s0_shift + (m + n * tau)/3 => (kx, ky) = 2*pi*(0.39/3 + m/3, 0.21/3 + n/3) wrapped to [-pi, pi)
    pred_coords = []
    for m in (-1, 0, 1):
        for n in (-1, 0, 1):
            px = ((2.0 * np.pi * (0.39 / 3.0 + m / 3.0) + np.pi) % (2.0 * np.pi)) - np.pi
            py = ((2.0 * np.pi * (0.21 / 3.0 + n / 3.0) + np.pi) % (2.0 * np.pi)) - np.pi
            pred_coords.append((float(px), float(py)))

    # Trace K_h wrt unimodular metric h matching tau:
    # h_xx = 1/Im(tau), h_xy = Re(tau)/Im(tau), h_yy = |tau|^2/Im(tau) (det h = 1!)
    # h^{xx} = |tau|^2/Im(tau), h^{xy} = -Re(tau)/Im(tau), h^{yy} = 1/Im(tau)
    im_t, re_t, abs2_t = np.imag(tau), np.real(tau), np.abs(tau) ** 2
    tr_h_g = (abs2_t * geom["g_xx"] - 2.0 * re_t * geom["g_xy"] + geom["g_yy"]) / im_t
    K_h = float(np.sum(tr_h_g) * (dk * dk) / (2.0 * np.pi))

    res_ob = {
        "tau_true": [float(re_t), float(im_t)],
        "tau_extracted_mean": [round(float(np.real(tau_mean)), 4), round(float(np.imag(tau_mean)), 4)],
        "chern": geom["chern"],
        "K_euclidean": round(geom["K"], 4),
        "K_tau_metric": round(K_h, 4),
        "tr_h_g_min": round(float(np.min(tr_h_g)), 4),
        "n_pos_vortices": int(np.sum(vortex_charge_grid[vortex_charge_grid > 0])),
        "n_neg_vortices": int(np.sum(np.abs(vortex_charge_grid[vortex_charge_grid < 0]))),
        "max_lattice_integer_error": max_int_err_ob,
        "min_D4_spatial_QGT_violation": round(min_spatial_D4_violation, 4),
        "min_D4T_full_QGT_violation": round(min_qgt_sym_violation, 4),
        "vortex_coords": vortex_coords,
        "abel_predicted_coords": pred_coords,
        "W_abs_grid": np.abs(W_plus),
        "tr_h_g_grid": tr_h_g,
        "tau_re_grid": np.real(tau_field),
        "tau_im_grid": np.imag(tau_field),
    }
    print(
        f"[Oblique tau={tau} R2] C={geom['chern']} | K_tau={K_h:.4f} (K_eucl={geom['K']:.4f}) | "
        f"tau_est={np.real(tau_mean):.3f}+{np.imag(tau_mean):.3f}i | "
        f"Vortices (+)/(-): {res_ob['n_pos_vortices']}/{res_ob['n_neg_vortices']} "
        f"(int_err={max_int_err_ob:.2e}, min_D4_viol={min_spatial_D4_violation:.3f}, min_D4T_viol={min_qgt_sym_violation:.3f})"
    )
    return res_ob


# =============================================================================
# 6. Experiment 5: d = r = 4 (N = 4) Elliptic Quartic in CP^3 -> 16 W_4 Vortices
# =============================================================================
def run_c4_quartic_vortices(M=96, tau=1j):
    """
    Verify the general complete-system d^2 torsion vortex law at d = r = 4 (N = 4):
    an elliptic quartic normal curve E_tau -> CP^3 truncated to short-range hoppings
    R_cut = 2 and R_cut = 3, hosting (n_+, n_-) = (16, 0) simple positive vortices
    of the rank-4 chiral Wronskian W_4(k) = det(u, d_z u, d_z^2 u, d_z^3 u) near E_tau[4].
    """
    dk = 2.0 * np.pi / M
    # Generic grid offset avoids placing a vertex directly on E_tau[4] zeros
    k_1d = np.linspace(-np.pi, np.pi, M, endpoint=False) + 0.31 * dk
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")

    # Four linearly independent degree-4 theta sections with centered torsion coset p_0 = (1+tau)/8
    # (S_0 = (1+tau)/2, placing all 16 zeros at {-3*pi/4, -pi/4, pi/4, 3*pi/4}^2 strictly inside [-pi, pi)^2)
    sh4 = (1.0 + tau) / 8.0
    base_z4 = [
        [0.00 + 0.00j, 0.47 + 0.12j, -0.21 + 0.39j, -0.26 - 0.51j],
        [0.25 + 0.25j, -0.33 + 0.18j, 0.14 - 0.44j, -0.06 + 0.01j],
        [-0.41 - 0.11j, 0.19 - 0.29j, 0.35 + 0.37j, -0.13 + 0.03j],
        [0.11 - 0.38j, -0.44 + 0.31j, -0.08 - 0.27j, 0.41 + 0.34j],
    ]
    zeros_c4 = [[w + sh4 for w in row] for row in base_z4]
    P_id, _ = build_holomorphic_projector(kx, ky, tau, zeros_c4)

    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    U_mix, _ = np.linalg.qr(A)
    P_rot = np.einsum("ab,...bc,dc->...ad", U_mix, P_id, np.conj(U_mix))
    I4 = np.broadcast_to(np.eye(4, dtype=np.complex128), P_rot.shape)
    H_ideal = (I4 - P_rot) - 2.0 * P_rot

    c0 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    c1 = np.array([-1 / 60, 3 / 20, -3 / 4, 0.0, 3 / 4, -3 / 20, 1 / 60]) / dk
    c2 = np.array([1 / 90, -3 / 20, 3 / 2, -49 / 18, 3 / 2, -3 / 20, 1 / 90]) / (dk ** 2)
    c3 = np.array([1 / 8, -1.0, 13 / 8, 0.0, -13 / 8, 1.0, -1 / 8]) / (dk ** 3)
    weights = [c0, c1, c2, c3]

    denom_tau = np.conj(tau) - tau
    cx = 2.0 * np.pi * np.conj(tau) / denom_tau
    cy = -2.0 * np.pi / denom_tau

    out = {}
    for label, R_cut in [("R2", 2), ("R3", 3), ("R4", 4), ("Exact", None)]:
        H_cur = H_ideal if R_cut is None else truncate_hamiltonian_fourier(H_ideal, R_cut)
        geom = compute_band_geometry(H_cur, band_idx=0)
        u = geom["u"]  # (M, M, 4)

        rho_bar = np.mean(geom["P"], axis=(0, 1))
        rho_eigs = np.sort(np.real(np.linalg.eigvalsh(rho_bar)))[::-1]

        def shifted_aligned(dx_s, dy_s):
            u_s = np.roll(np.roll(u, -dx_s, axis=0), -dy_s, axis=1)
            ov = np.sum(np.conj(u) * u_s, axis=-1, keepdims=True)
            return u_s * np.conj(ov / (np.abs(ov) + 1e-15))

        patch = np.zeros((7, 7, M, M, 4), dtype=np.complex128)
        for ix, sx in enumerate(range(-3, 4)):
            for iy, sy in enumerate(range(-3, 4)):
                patch[ix, iy] = shifted_aligned(sx, sy)

        def dxy(ox, oy):
            return np.einsum("i,j,ijxyc->xyc", weights[ox], weights[oy], patch)

        uz = cx * dxy(1, 0) + cy * dxy(0, 1)
        uzz = (cx ** 2) * dxy(2, 0) + 2.0 * cx * cy * dxy(1, 1) + (cy ** 2) * dxy(0, 2)
        uzzz = (
            (cx ** 3) * dxy(3, 0)
            + 3.0 * (cx ** 2) * cy * dxy(2, 1)
            + 3.0 * cx * (cy ** 2) * dxy(1, 2)
            + (cy ** 3) * dxy(0, 3)
        )

        W4 = np.linalg.det(np.stack([u, uz, uzz, uzzz], axis=-1))

        def unit_phase(z_arr):
            return z_arr / (np.abs(z_arr) + 1e-18)

        ux_nb = np.roll(u, -1, axis=0)
        uy_nb = np.roll(u, -1, axis=1)
        uxy_nb = np.roll(ux_nb, -1, axis=1)
        Ux = unit_phase(np.sum(np.conj(u) * ux_nb, axis=-1))
        Uy = unit_phase(np.sum(np.conj(u) * uy_nb, axis=-1))
        Ux_top = unit_phase(np.sum(np.conj(uy_nb) * uxy_nb, axis=-1))
        Uy_right = unit_phase(np.sum(np.conj(ux_nb) * uxy_nb, axis=-1))

        W00 = unit_phase(W4)
        W10 = np.roll(W00, -1, axis=0)
        W01 = np.roll(W00, -1, axis=1)
        W11 = np.roll(W10, -1, axis=1)

        dphi_b = np.angle(np.conj(W00) * W10 * (np.conj(Ux) ** 4))
        dphi_r = np.angle(np.conj(W10) * W11 * (np.conj(Uy_right) ** 4))
        dphi_t = np.angle(np.conj(W11) * W01 * (Ux_top ** 4))
        dphi_l = np.angle(np.conj(W01) * W00 * (Uy ** 4))

        F_berry = np.angle(Ux * Uy_right * np.conj(Ux_top) * np.conj(Uy))
        vraw = (dphi_b + dphi_r + dphi_t + dphi_l + 4.0 * F_berry) / (2.0 * np.pi)
        max_int_err = float(np.max(np.abs(vraw - np.round(vraw))))
        vc = np.round(vraw).astype(int)

        pos_v = np.argwhere(vc > 0)
        vcoords = []
        for (ix, iy) in pos_v:
            kx_c = ((k_1d[ix] + 0.5 * dk + np.pi) % (2.0 * np.pi)) - np.pi
            ky_c = ((k_1d[iy] + 0.5 * dk + np.pi) % (2.0 * np.pi)) - np.pi
            vcoords.append((float(kx_c), float(ky_c), int(vc[ix, iy])))

        out[label] = {
            "chern": geom["chern"],
            "K": geom["K"],
            "trace_defect": geom["trace_defect"],
            "tr_g_min": float(np.min(geom["tr_g"])),
            "orbital_eigs": rho_eigs.tolist(),
            "n_pos_vortices": int(np.sum(vc[vc > 0])),
            "n_neg_vortices": int(np.sum(np.abs(vc[vc < 0]))),
            "max_int_err": max_int_err,
            "vortex_coords": vcoords,
            "W_abs_grid": np.abs(W4),
            "tr_g_grid": geom["tr_g"],
        }
        print(
            f"[C4 Quartic {label}] C={geom['chern']} | K={geom['K']:.4f} | "
            f"min_Tr(g)={out[label]['tr_g_min']:.4f} | "
            f"Vortices (+)/(-): {out[label]['n_pos_vortices']}/{out[label]['n_neg_vortices']} "
            f"(int_err={max_int_err:.2e})"
        )
    return out


if __name__ == "__main__":
    print("=== Running Experiment 1: |C|=1 Bubbling vs |C|=2 Convergence ===")
    res1 = run_bubbling_optimization(M=64, R_cuts=(1, 2, 3, 4))

    print("\n=== Running Experiment 2: |C|=2 N=3 State Cloning & 4 Dark Points ===")
    res2 = run_c2_three_band_cloning(M=60, tau=1j)

    print("\n=== Running Experiment 3: |C|=3 N=3 9 Hesse Vortices & Atiyah Stability ===")
    res3 = run_c3_hesse_vortices(M=90, tau=1j)

    print("\n=== Running Experiment 4: Oblique Symmetry-Broken Modulus tau=0.28+0.92i ===")
    res4 = run_oblique_modulus_verification(M=90, tau=0.28 + 0.92j)

    print("\n=== Running Experiment 5: d=r=4 (N=4) Elliptic Quartic 16 W_4 Vortices ===")
    res5 = run_c4_quartic_vortices(M=96, tau=1j)

    # Save scalar summary JSON + compressed npz arrays for figure plotting
    summary = {
        "exp1_bubbling": {
            sec: {
                str(rc): {k: v for k, v in d.items() if not k.endswith("_grid")}
                for rc, d in sec_d.items()
            }
            for sec, sec_d in res1.items()
        },
        "exp2_c2_cloning": {
            lbl: {k: v for k, v in d.items() if not k.endswith("_grid")}
            for lbl, d in res2.items()
        },
        "exp3_c3_hesse": {
            lbl: (
                {k: v for k, v in d.items() if not k.endswith("_grid")}
                if lbl != "atiyah_splits"
                else d
            )
            for lbl, d in res3.items()
        },
        "exp4_oblique_tau": {k: v for k, v in res4.items() if not k.endswith("_grid")},
        "exp5_c4_quartic": {
            lbl: {k: v for k, v in d.items() if not k.endswith("_grid")}
            for lbl, d in res5.items()
        },
    }
    with open(os.path.join(OUT_DIR, "simulation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        os.path.join(OUT_DIR, "simulation_grids.npz"),
        c1_r1_omega=res1["C1"][1]["Omega_grid"],
        c1_r2_omega=res1["C1"][2]["Omega_grid"],
        c1_r3_omega=res1["C1"][3]["Omega_grid"],
        c1_r4_omega=res1["C1"][4]["Omega_grid"],
        c2_opt_r4_omega=res1["C2"][4]["Omega_grid"],
        c2_opt_r4_trg=res1["C2"][4]["tr_g_grid"],
        c2_n3_r2_E=res2["R2"]["E_grid"],
        c2_n3_r2_cloning=res2["R2"]["cloning_grid"],
        c2_n3_r2_trg=res2["R2"]["tr_g_grid"],
        c2_n3_r3_cloning=res2["R3"]["cloning_grid"],
        c2_n3_r3_trg=res2["R3"]["tr_g_grid"],
        c3_r2_trg=res3["R2"]["tr_g_grid"],
        c3_r2_Wabs=res3["R2"]["W_abs_grid"],
        c3_r2_vort=res3["R2"]["vortex_charge_grid"],
        c3_exact_Wabs=res3["Exact"]["W_abs_grid"],
        ob_r2_trhg=res4["tr_h_g_grid"],
        ob_r2_Wabs=res4["W_abs_grid"],
        ob_r2_tau_re=res4["tau_re_grid"],
        ob_r2_tau_im=res4["tau_im_grid"],
        c4_r2_Wabs=res5["R2"]["W_abs_grid"],
        c4_r2_trg=res5["R2"]["tr_g_grid"],
        c4_r3_Wabs=res5["R3"]["W_abs_grid"],
        c4_r3_trg=res5["R3"]["tr_g_grid"],
        c4_r4_Wabs=res5["R4"]["W_abs_grid"],
        c4_r4_trg=res5["R4"]["tr_g_grid"],
    )
    print("\nSaved simulation_summary.json and simulation_grids.npz successfully!")
