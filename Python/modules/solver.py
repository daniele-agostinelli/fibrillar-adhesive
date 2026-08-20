import numpy as np
from scipy.sparse.linalg import cg, LinearOperator
from scipy.fft import fft2, ifft2

# =========================================================================
# HELPER: Tilt displacement vector construction
# =========================================================================
def _build_tilt_displacement(P, G):
    X_phys = G['coords'][:, 0]
    Y_phys = G['coords'][:, 1]

    # Assuming theta >= 0, the "leading edge" (highest point) is at min(X).
    # Note: If you use negative theta, you might want to shift relative to max(X).
    X_ref = X_phys - np.min(X_phys)
    Y_ref = Y_phys - np.min(Y_phys)

    d_a = P['d_a']
    q = P['q']
    return - q * d_a * ( X_ref * np.tan(P['theta_xz']) + Y_ref * np.tan(P['theta_yz']) )

def _map_to_full(f_sub, mask, N):
    f_full = np.zeros(N)
    f_full[mask] = f_sub
    return f_full

# =========================================================================
# HELPER: Direct matrix solver (small N)
# =========================================================================
def _solve_matrix(K, mask_attached, u_unit_full):
    # Find indices relative to the dense matrix K['C_matrix']
    active_fib = np.isin(K['map_active_indices'], np.where(mask_attached)[0])

    C_sub = K['C_matrix'][np.ix_(active_fib, active_fib)]

    grid_idx_attached = K['map_active_indices'][active_fib]
    u_sub = u_unit_full[grid_idx_attached]

    try:
        f_active = np.linalg.solve(C_sub, u_sub)
    except np.linalg.LinAlgError:
        # Handle singular matrix case, returning zeros or a pseudoinverse result
        f_active = np.zeros_like(u_sub)

    return f_active

# =========================================================================
# HELPER: FFT-PCG solver (large N)
# =========================================================================
def _matvec_fft_operator(f_in, mask_attached, G, K):
    F_grid = np.zeros(G['N_grid'])
    F_grid[mask_attached] = f_in

    F_2D = F_grid.reshape((G['Ny'], G['Nx']))

    F_tran = fft2(F_2D, s=(K['N_fft_y'], K['N_fft_x']))
    U_tran = F_tran * K['fft_kernel']
    U_2D_padded = ifft2(U_tran)

    start_x = G['Nx'] -1
    end_x = start_x + G['Nx']
    start_y = G['Ny'] -1
    end_y = start_y + G['Ny']

    U_bl_2D = U_2D_padded[start_y:end_y, start_x:end_x]
    u_bl = np.real(U_bl_2D.ravel())

    u_fib = K['C_fib'] * F_grid
    u_total = u_bl + u_fib

    return u_total[mask_attached]

def _solve_fft_pcg(G, K, mask_attached, u_unit_full):
    b = u_unit_full[mask_attached]
    n_active = len(b)

    def A_fun(f):
        return _matvec_fft_operator(f, mask_attached, G, K)

    A = LinearOperator((n_active, n_active), matvec=A_fun)

    diag_term = K['C_fib'][mask_attached] + K['alpha_hat'] * 16 / (3 * np.pi)

    def M_fun(r):
        return r / diag_term

    M = LinearOperator((n_active, n_active), matvec=M_fun)

    # Note: Scipy's cg returns a tuple (x, info)
    f_iter, info = cg(A, b, rtol=1e-8, atol=1e-10, maxiter=200, M=M)
    if info != 0:
        print(f"Warning: cg did not converge. Info: {info}")

    return _map_to_full(f_iter, mask_attached, G['N_grid'])


# =========================================================================
# Main Solver Function
# =========================================================================
def solver(P, G, K):
    """
    Module 3: Event-driven simulation engine

    Performs the quasi-static pull-off simulation. It advances the prescribed
    displacement (u0) analytically to the exact moment of the next fibril
    detachment, rather than using fixed time steps.

    INPUTS:
       P : Configuration dictionary
       G : Geometry dictionary (masks and dimensions)
       K : Kernel dictionary (Compliance matrix or FFT kernel)

     OUTPUT:
       S : Dictionary containing simulation history
    """
    print(f"Solver: Starting event-driven loop ({P['method']} mode)...")

    # --- 1. Initialization ---
    mask_detached = G['mask_passive'].copy()
    u_current = 0
    u_hist = [0]
    F_hist = [0]

    u_tilt_full = K['alpha_hat'] * _build_tilt_displacement(P, G)
    u_flat_full = np.ones(G['N_grid'])

    while np.sum(~mask_detached) > 0:
        mask_attached = ~mask_detached

        #  --- 2. Solve two linear systems (superposition) ---
        # System 1: Response to flat pull (u=1)
        # System 2: Response to fixed tilt (u = u_tilt)
        if P['method'].lower() == 'matrix':
            f_flat = _solve_matrix(K, mask_attached, u_flat_full)
            f_tilt = _solve_matrix(K, mask_attached, u_tilt_full)
            f_flat_full = _map_to_full(f_flat, mask_attached, G['N_grid'])
            f_tilt_full = _map_to_full(f_tilt, mask_attached, G['N_grid'])
        else:
            f_flat_full = _solve_fft_pcg(G, K, mask_attached, u_flat_full)
            f_tilt_full = _solve_fft_pcg(G, K, mask_attached, u_tilt_full)

        # --- 3. Critical event detection ---
        critical_disps = np.full(G['N_grid'], np.inf)
        valid_check = mask_attached & (f_flat_full > np.finfo(float).eps)

        numerator = 1.0 - f_tilt_full[valid_check]
        denominator = f_flat_full[valid_check]
        critical_disps[valid_check] = numerator / denominator

        u_next = np.min(critical_disps)

        # --- 4. Avalanche handling and state update ---
        tol = 1e-6
        if u_next <= u_current * (1 + tol):
            to_detach = mask_attached & (critical_disps <= u_current * (1 + tol))
            mask_detached[to_detach] = True
            continue

        u_current = u_next
        f_current = u_current * f_flat_full + f_tilt_full

        # Handle buckling (if f_c is defined, compressive loads are capped)
        if P['f_c'] != -np.inf:
            f_current[f_current < P['f_c']] = P['f_c']

        F_total_norm = np.sum(f_current[mask_attached]) / G['N_active']

        u_hist.append(u_current)
        F_hist.append(F_total_norm)

        to_detach = mask_attached & (critical_disps <= u_next * (1 + tol))
        mask_detached[to_detach] = True

    u_hist.append(u_current + 1e-9)
    F_hist.append(0)

    # Prepare output
    S = {}
    S['u_history'] = np.array(u_hist)
    S['F_history'] = np.array(F_hist)
    max_F_idx = np.argmax(S['F_history'])
    S['F_max'] = S['F_history'][max_F_idx]
    S['u_at_Fmax'] = S['u_history'][max_F_idx]

    print(f"Solver: Finished. F_max = {S['F_max']:.4f} at u = {S['u_at_Fmax']:.4f}")

    return S
