import warnings
import numpy as np
from scipy.fft import fft2, ifft2

# Backing-layer self-term (mean displacement under uniform traction on a disc of radius a)
SELF = 16.0 / (3.0 * np.pi)


def bl_apply_fft(F_grid, G, K):
    """
    Backing-layer displacement of a force field on the full grid, WITHOUT the factor alpha_hat:
    zero-padded FFT convolution with the base kernel (1/r off-centre, 16/(3 pi) at the centre).
    """
    F_2D = F_grid.reshape((G['Ny'], G['Nx']))
    U = ifft2(fft2(F_2D, s=(K['N_fft_y'], K['N_fft_x'])) * K['fft_kernel'])
    U = U[G['Ny'] - 1:2 * G['Ny'] - 1, G['Nx'] - 1:2 * G['Nx'] - 1]
    return np.real(U).ravel()


def kernel(P, G):
    """
    Module 2: Mechanical kernel construction

    Constructs the elasticity operators for the simulation.

    Returns a dict K with
        alpha_hat   : alpha*(1-nu)*p*d_a/n
        C_fib       : [N_grid] dimensionless fibril compliance E_f/E_i (0 on passive sites)
        C_matrix    : dense compliance matrix of the initially active fibrils ('matrix' mode)
        fft_kernel  : FFT of the alpha_hat-FREE base kernel ('fft' mode)
        map_active_indices
    """
    print(f"Kernel: Building elasticity model using {P['method']} method...")
    K = {}

    # --- 1. Initialization ---
    method = P['method'].lower()
    d_a = P['d_a']

    idx_active = np.where(G['mask_active'])[0]
    coords_act = G['coords'][idx_active]
    N_act = len(idx_active)
    p = np.sqrt(3) if P['fib_distr'].lower() == 'triang' else 2
    K['alpha_hat'] = P['alpha'] * (1 - P['nu']) * p * d_a / P['n']
    K['map_active_indices'] = idx_active

    # Misalignment: u_i/u_ref = u0 - [ (x_i/d)*Lambda_xz + (y_i/d)*Lambda_yz ] (see solver); independent of the
    # backing layer (also valid for RBL).

    # --- 2. Base backing-layer operator (alpha_hat-free) ---------------------------------------
    if method == 'matrix':
        dx = coords_act[:, 0][:, np.newaxis] - coords_act[:, 0]
        dy = coords_act[:, 1][:, np.newaxis] - coords_act[:, 1]
        dist = np.sqrt(dx ** 2 + dy ** 2)
        C0 = np.zeros((N_act, N_act))
        off = dist > 1e-9
        C0[off] = 1.0 / (d_a * dist[off])
        np.fill_diagonal(C0, SELF)
    else:
        Nx, Ny = G['Nx'], G['Ny']
        X, Y = np.meshgrid(np.arange(-(Nx - 1), Nx), np.arange(-(Ny - 1), Ny), indexing='xy')
        if P['fib_distr'].lower() == 'triang':
            X_phys, Y_phys = X / 2.0, Y * np.sqrt(3) / 2.0
        else:
            X_phys, Y_phys = X.astype(float), Y.astype(float)
        R_dimless = d_a * np.sqrt(X_phys ** 2 + Y_phys ** 2)
        C_kernel = np.zeros_like(X_phys, dtype=float)
        valid = R_dimless > 1e-9
        C_kernel[valid] = 1.0 / R_dimless[valid]
        C_kernel[Ny - 1, Nx - 1] = SELF
        K['N_fft_x'], K['N_fft_y'] = 2 * Nx, 2 * Ny
        K['fft_kernel'] = fft2(C_kernel, s=(K['N_fft_y'], K['N_fft_x']))

    # --- 3. Fibril compliance (diagonal term), optionally graded -----------------------------
    K['C_fib'] = np.ones(G['N_grid'])
    if P.get('GRAD', False):
        print('Kernel: Applying graded stiffness optimization...')
        # interaction potential psi_i = sum_{j in A, j != i} 1/r~_ij
        if method == 'matrix':
            psi = C0.sum(axis=1) - SELF
        else:  # same FFT operator as the solver: no dense N x N arrays
            ones = np.zeros(G['N_grid']); ones[idx_active] = 1.0
            psi = bl_apply_fft(ones, G, K)[idx_active] - SELF
        x_avg, y_avg = coords_act[:, 0].mean(), coords_act[:, 1].mean()
        correction = K['alpha_hat'] * (psi.mean() - psi) + (
            P['Lambda_xz'] * (x_avg - coords_act[:, 0]) + P['Lambda_yz'] * (y_avg - coords_act[:, 1]))
        C_act = 1.0 + correction

        # Feasibility: E_f/E_i must be positive (E_i finite and positive)
        c_floor = P.get('GRAD_Cmin', 0.1)
        bad = C_act < c_floor
        if np.any(bad):
            msg = (f"Graded stiffness infeasible: min(E_f/E_i) = {C_act.min():.3g} < {c_floor:g} "
                   f"for {int(bad.sum())} of {N_act} fibrils (max(E_f/E_i) = {C_act.max():.3g}). "
                   f"Reduce alpha (beta) or the misalignment Lambda, or set P['GRAD_clip']=True.")
            if P.get('GRAD_clip', False):
                warnings.warn(msg + f" Clipping to {c_floor:g}: ELS is no longer exact.")
                C_act = np.maximum(C_act, c_floor)
            else:
                raise ValueError(msg)
        print(f"Kernel: graded stiffness E_i/E_f in [{1 / C_act.max():.3g}, {1 / C_act.min():.3g}]")
        K['C_fib'][idx_active] = C_act
    K['C_fib'][G['mask_passive']] = 0.0

    # --- 4. Dense matrix assembly ('matrix' mode) -------------------------------------------
    if method == 'matrix':
        K['C_matrix'] = K['alpha_hat'] * C0 + np.diag(K['C_fib'][idx_active])

    return K
