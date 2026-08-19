import numpy as np
from scipy.fft import fft2

def kernel(P, G):
    """
    Module 2: Mechanical kernel construction

    Constructs the elasticity operators for the simulation.

    Args:
        P (dict): Config struct (contains physics parameters d_a, nu, alpha, etc.)
        G (dict): Geometry struct (contains coords, masks, grid dimensions)

    Returns:
        dict: A dictionary 'K' containing elasticity operators.
    """
    print(f"Kernel: Building elasticity model using {P['method']} method...")
    K = {}

    # --- 1. Effective fibril compliance (diagonal term) ---
    if P['alpha'] == 0:
        h_a_base = 1.0  # Stiff limit case
    else:
        p = np.sqrt(3) if P['fib_distr'].lower() == 'triang' else 2
        h_a_base = (1 + P['nu']) * P['n'] / (p * P['alpha'] * P['d_a'])

    h_a_vec = h_a_base * np.ones(G['N_grid'])

    # Identify active fibrils
    idx_active = np.where(G['mask_active'])[0]
    coords_act = G['coords'][idx_active]

    # Graded stiffness implementation
    if P.get('GRAD', False):
        print('Kernel: Applying graded stiffness optimization...')
        # Psi = Sum(1/r) normalized by spacing
        dx = coords_act[:, 0][:, np.newaxis] - coords_act[:, 0]
        dy = coords_act[:, 1][:, np.newaxis] - coords_act[:, 1]
        dist = np.sqrt(dx**2 + dy**2)
        np.fill_diagonal(dist, np.inf)
        psi = np.sum(1. / dist, axis=1) / P['d_a']
        # Gradient Correction Terms
        psi_avg = np.mean(psi)
        x_avg = np.mean(coords_act[:, 0])
        y_avg = np.mean(coords_act[:, 1])

        correction = (1 - P['nu']**2) * (
            (psi_avg - psi) +
            P['d_a'] * P['q'] * (
                    (x_avg - coords_act[:, 0]) * np.tan(P['theta_xz']) +
                    (y_avg - coords_act[:, 1]) * np.tan(P['theta_yz'])
            )
        )
        h_a_vec[idx_active] += correction

    h_a_vec[G['mask_passive']] = 0
    K['C_fib'] = h_a_vec / (1 - P['nu']**2)

    # --- 2. Interaction terms ---
    if P['method'].lower() == 'matrix':
        # --- 2a. MATRIX MODE: Direct matrix assembly ---
        C = np.diag(K['C_fib'][idx_active])

        if not P.get('RBL', False):
            dx = coords_act[:, 0][:, np.newaxis] - coords_act[:, 0]
            dy = coords_act[:, 1][:, np.newaxis] - coords_act[:, 1]
            dist = np.sqrt(dx**2 + dy**2)

            mask_off_diag = dist > 1e-9
            C[mask_off_diag] += 1. / (P['d_a'] * dist[mask_off_diag])

            bl_self = 16 / (3 * np.pi)
            np.fill_diagonal(C, C.diagonal() + bl_self)

        K['C_matrix'] = C
        K['map_active_indices'] = idx_active

    else:
        # --- 2b. FFT MODE: Convolution kernel ---
        Nx = G['Nx']
        Ny = G['Ny']

        x_range = np.arange(-(Nx - 1), Nx)
        y_range = np.arange(-(Ny - 1), Ny)
        X, Y = np.meshgrid(x_range, y_range, indexing='xy')

        if P['fib_distr'].lower() == 'triang':
            X_phys = X / 2.0
            Y_phys = Y * np.sqrt(3) / 2.0
        else:
            X_phys = X.astype(float)
            Y_phys = Y.astype(float)

        C_kernel = np.zeros_like(X_phys, dtype=float)

        if not P.get('RBL', False):
            R_dimless = P['d_a'] * np.sqrt(X_phys ** 2 + Y_phys ** 2)

            mask_valid = R_dimless > 1e-9
            C_kernel[mask_valid] = 1. / R_dimless[mask_valid]

            C_kernel[Ny-1, Nx-1] = 16 / (3 * np.pi)

        K['N_fft_x'] = 2 * Nx
        K['N_fft_y'] = 2 * Ny
        K['fft_kernel'] = fft2(C_kernel, s=(K['N_fft_y'], K['N_fft_x']))

    return K
