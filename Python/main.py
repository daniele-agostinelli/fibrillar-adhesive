import warnings
import numpy as np
from scipy.optimize import brentq
from modules.geometry import geometry
from modules.kernel import kernel, bl_apply_fft
from modules.solver import solver
from modules.output import output


def run_simulation(P):
    """
    Runs the fibrillar adhesive simulation with the given parameters.

    Args:
        P (dict): A dictionary containing the simulation parameters. It is completed IN PLACE with the
                  derived quantities P['RBL'], P['beta_target'], P['alpha'], P['beta'] (see resolve_params).

    Returns:
        tuple: A tuple containing the simulation results (G, S) or (None, None) if the defect is too large.
    """

    # =========================================================================
    # 1.2. SETUP (Derived physics)
    # =========================================================================
    # beta_target / RBL -> alpha (single source of truth, consistent by construction)
    resolve_params(P)

    # =========================================================================
    # 2. SIMULATION
    # =========================================================================
    if P['RBL']:
        print("Simulating rigid backing layer (RBL: beta=1, alpha=0)...")
    else:
        print(f"Simulating Beta={P['beta']:.2f} (Alpha={P['alpha']:.3g})...")
    print(f"Misalignment: Lambda = ({P['Lambda_xz']:.4g}, {P['Lambda_yz']:.4g}) per fibril spacing")
    # --- Module 1: GEOMETRY GENERATION ---
    G = geometry(P)

    # --- Module 2: KERNEL CONSTRUCTION ---
    K = kernel(P, G)
    if P.get('check_spd', False):          # optional: certify symmetric positive definiteness for PCG/Cholesky
        check_spd(P, G, K)

    # Run event-driven detachment simulation
    if G['N_active'] > 0:
        # --- MODULE 3: SOLVER ---
        S = solver(P, G, K)

        # --- MODULE 4: OUTPUT ---
        return G, S
    else:
        print('Warning: Defect is too large; no active fibrils remaining.')
        return None, None


def main():
    """
    Main script for Fibrillar Adhesive Simulation.
    This script coordinates the modular architecture to simulate the detachment
    of bio-inspired fibrillar adhesives with defects.
    """
    # =========================================================================
    # 1.1. SETUP (User inputs)
    # =========================================================================
    P = {}

    # Geometry
    P['n'] = 25        # Fibrils along diameter
    P['fib_distr'] = "triang"  # Lattice type: 'square' or 'triang'
    P['shape'] = "circ"        # Adhesive shape: 'circ', 'square'

    # Defect location and size
    P['delta'] = 0.2          # Defect area ratio (Area_defect / Area_total)
    P['r_bar'] = [1, 0]       # Defect location [r_x,r_y] (0 = center, 1 = edge)

    # Fibril and backing-layer parameters (the model is completely determined by these and the geometry)
    P['d_a'] = 2.5            # Dimensionless fibril spacing d/a (>= 2)
    P['nu'] = 0.5             # Poisson's ratio of the backing layer (irrelevant for a rigid backing layer)

    # --- BACKING LAYER: choose HOW it is specified with P['BL_input'].  Only the selected input is used; the other one
    #     is ignored and overwritten by its derived value (so the two can never contradict each other).
    P['BL_input'] = 'beta'    # 'beta' : prescribe the effective backing-layer compliance beta >= 1
                              #          (beta = 1: rigid; the pull-off force of a defect-free patch scales as beta^(-1/2))
                              # 'alpha': prescribe alpha = (1+nu) (E_f/E)/h~ * n/(p d~) >= 0, i.e. the ratio between
                              #          the fibril stiffness and the backing-layer stiffness (E: backing-layer modulus,
                              #          h~ = h/a, p = 2 or sqrt(3) for square or triangular lattice); 0: rigid,
                              #          large alpha: compliant. Helper: alpha_from_properties(...)
    P['beta_target'] = 1.2    # used if BL_input = 'beta'
    P['alpha'] = 0.151        # used if BL_input = 'alpha' (alpha = 0.151 corresponds to beta = 1.2)
    P['RBL'] = False          # True: rigid backing layer (E -> infinity). It FORCES alpha = 0, beta = 1 (any BL_input).

    # --- MISALIGNMENT: choose HOW it is specified with P['tilt_input'] (same rule: the unused inputs are ignored).
    P['tilt_input'] = 'Lambda'  # 'Lambda': prescribe the signed stretch difference between NEIGHBORING fibrils along x / y,
                                #           in units of the critical fibril stretch u_ref:
                                #           Lambda = d~ s tan(theta) = d tan(theta)/u_ref   (0 = aligned loading)
                                #           (independent of the patch size; across a patch of n fibrils: n*Lambda)
                                # 'angles': prescribe the misalignment angles (degrees) and the fibril parameter
                                #           s = a/u_ref = pi a^2 E_f/(h~ f_max) = 1/(h~ eps_c); Lambda is then derived.
                                #           (s is not needed if both angles are zero.) Helper: s_from_properties(...)
    P['Lambda_xz'] = 0.0      # used if tilt_input = 'Lambda'
    P['Lambda_yz'] = 0.0
    P['theta_xz_deg'] = 0.0   # used if tilt_input = 'angles': misalignment angles in DEGREES
    P['theta_yz_deg'] = 0.0
    P['s'] = 0.04             # used if tilt_input = 'angles'
    P['f_c'] = 0.0            # Buckling bound, used ONLY to cap the reported force (0: slender fibrils, -inf: no buckling).
                              # S['cap_active'] tells whether it ever acted; if False the result is exact.
    P['GRAD'] = False         # Graded stiffness flag (needs E_f/E_i > 0: feasible only up to beta ~ 3.5 for nu = 0.5)

    # Solver settings
    P['method'] = "FFT"           # Solver: 'Matrix' or 'FFT'
    P['avalanche'] = 'sequential' # 'sequential' or 'batch' (faster: removes all overloaded fibrils at once)
    P['tol_event'] = 1e-7         # relative tolerance for overload detection
    P['check_spd'] = True         # verify symmetric positive definiteness of the compliance operator
    # Additional settings for FFT solver
    P['pcg_rtol'] = 1e-10
    P['pcg_maxiter'] = 1000
    # Additional settings for case of graded stiffness
    P['GRAD_Cmin'] = 0.1          # smallest admissible E_f/E_i; error if violated
    P['GRAD_clip'] = False        # True: clip E_f/E_i at GRAD_Cmin instead of raising an error (ELS no longer exact)

    G, S = run_simulation(P)

    if G and S:
        output(P, G, S, 'plot') # 'plot', 'save' or 'both'


# =========================================================================
# HELPERS
# =========================================================================

def resolve_params(P):
    """
    Helper: reads the inputs selected by P['BL_input'] and P['tilt_input'] and completes P (in place) with ALL the
    derived quantities  P['RBL'], P['alpha'], P['beta'], P['beta_target'], P['Lambda_xz'], P['Lambda_yz'].
    The model uses only alpha_hat = alpha (1-nu) p d~ / n = (1-nu^2) (E_f/E)/h~ and Lambda; inputs that are not selected
    are ignored and overwritten by their derived values, so contradictory inputs are impossible.

    Backing layer   BL_input = 'beta'  : P['beta_target'] >= 1   (alpha obtained by inverting beta(alpha))
                    BL_input = 'alpha' : P['alpha'] in [0, 100]  (beta obtained from beta(alpha))
                    alpha = 0 <=> beta = 1 <=> rigid backing layer (E -> infinity). P['RBL'] = True FORCES this state
                    (nu is then irrelevant) and a conflicting input is overridden with a warning; conversely,
                    beta = 1 (alpha = 0) sets P['RBL'] = True.
    Misalignment    tilt_input = 'Lambda' : P['Lambda_xz'], P['Lambda_yz'] (signed; 0 = aligned)
                    tilt_input = 'angles' : P['theta_xz_deg'], P['theta_yz_deg'] (degrees) and P['s'] (needed only if
                                            an angle is non-zero), with Lambda = d~ s tan(theta)
    Lambda_xz = d~ s tan(theta_xz) = d tan(theta_xz)/u_ref is the stretch difference between two neighboring fibrils
    along x, in units of the critical stretch u_ref of a fibril (same for y); it does not depend on the patch size (the
    total difference across n fibrils is n*Lambda). s = a/u_ref = pi a^2 E_f/(h~ f_max); the angles enter ONLY through
    Lambda. The misalignment is NOT affected by RBL.
    """
    if P['d_a'] < 2:
        raise ValueError("d_a = d/a must be >= 2 (fibrils would overlap).")

    # ---------------- backing layer ----------------
    bmax = beta_fun(100.0)
    mode = str(P.get('BL_input', '')).lower()
    if mode == 'beta':
        bt = P['beta_target']
        if not (1 <= bt <= bmax):
            raise ValueError(f"beta_target must lie in [1, {bmax:.0f}].")
        rbl_in = abs(bt - 1) < 1e-12
        alpha = 0.0 if rbl_in else brentq(lambda x: beta_fun(x) - bt, 0.0, 100.0)   # beta(alpha) is increasing
    elif mode == 'alpha':
        alpha = P['alpha']
        if not (np.isfinite(alpha) and 0 <= alpha <= 100):
            raise ValueError("alpha must lie in [0, 100] (alpha = 0: rigid backing layer).")
        rbl_in = abs(alpha) < 1e-12
    else:
        raise ValueError("P['BL_input'] must be 'beta' or 'alpha'.")
    if P['RBL']:
        if not rbl_in:
            warnings.warn(f"RBL = True overrides the backing-layer input ({mode} = "
                          f"{P['beta_target'] if mode == 'beta' else P['alpha']:g}): a rigid backing layer means "
                          f"alpha = 0, beta = 1, and nu is irrelevant.")
        rbl = True
    else:
        rbl = rbl_in
    if rbl:
        alpha = 0.0
    P['RBL'] = rbl
    P['alpha'] = alpha
    P['beta'] = beta_fun(alpha)
    P['beta_target'] = P['beta']

    # ---------------- misalignment ----------------
    mode = str(P.get('tilt_input', '')).lower()
    if mode == 'lambda':
        Lxz, Lyz = P['Lambda_xz'], P['Lambda_yz']
    elif mode == 'angles':
        if 'theta_xz_deg' not in P or 'theta_yz_deg' not in P:
            raise ValueError("tilt_input = 'angles' requires P['theta_xz_deg'] and P['theta_yz_deg'] (degrees; 0 = aligned).")
        thx, thy = P['theta_xz_deg'], P['theta_yz_deg']
        if not (np.isfinite(thx) and np.isfinite(thy) and abs(thx) < 90 and abs(thy) < 90):
            raise ValueError("The misalignment angles must be finite and lie in (-90, 90) degrees.")
        if thx != 0 or thy != 0:
            if not (np.isfinite(P.get('s', np.nan)) and P['s'] > 0):
                raise ValueError("P['s'] = a/u_ref = pi a^2 E_f/(h~ f_max) > 0 is required when an angle is non-zero.")
            Lxz, Lyz = tilt_to_Lambda(P['d_a'], P['s'], np.tan(np.deg2rad(thx)), np.tan(np.deg2rad(thy)))
        else:
            Lxz, Lyz = 0.0, 0.0
    else:
        raise ValueError("P['tilt_input'] must be 'Lambda' or 'angles'.")
    if not (np.isfinite(Lxz) and np.isfinite(Lyz)):
        raise ValueError("The misalignment Lambda_xz, Lambda_yz must be finite numbers.")
    P['Lambda_xz'], P['Lambda_yz'] = float(Lxz), float(Lyz)
    return P


def tilt_to_Lambda(d_a, s, tan_xz=0.0, tan_yz=0.0):
    """Helper: converts a physical misalignment (tan of the angles; fibril parameter
    s = a/u_ref = pi a^2 E_f/(h~ f_max)) into the model inputs Lambda = d~ s tan(theta)."""
    return d_a * s * tan_xz, d_a * s * tan_yz


def alpha_from_properties(n, d_a, nu, Ef_over_E, h_tilde, fib_distr='square'):
    """Helper: backing-layer parameter alpha = (1+nu) (E_f/E)/h~ * n/(p d~) from the material/geometric properties
    (E_f: fibril modulus, E: backing-layer modulus, h~ = h/a fibril aspect ratio, p = 2 / sqrt(3) for a square /
    triangular lattice). Equivalent: alpha_hat = alpha (1-nu) p d~/n = (1-nu^2) (E_f/E)/h~."""
    p = np.sqrt(3) if str(fib_distr).lower() == 'triang' else 2.0
    return (1 + nu) * Ef_over_E / h_tilde * n / (p * d_a)


def s_from_properties(a, E_f, h_tilde, f_max):
    """Helper: fibril parameter s = a/u_ref = pi a^2 E_f/(h~ f_max) = 1/(h~ eps_c), with the fibril radius a, modulus
    E_f, aspect ratio h~ = h/a and maximum (detachment) force f_max (consistent units: s is dimensionless)."""
    return np.pi * a**2 * E_f / (h_tilde * f_max)


def beta_fun(a):
    """
    Helper: beta-alpha relation, beta(alpha) = c(alpha) - (alpha/2) c'(alpha), with the structural compliance
    c(alpha) ~ (pi^2 alpha^2 + 46.4 alpha + 16)/(4 alpha + 16) of Long et al. (2008).
    beta(0) = 1 (rigid backing layer), beta is increasing, beta(7) ~ 10, beta(100) ~ 125.
    """
    num = np.pi**2 * a**2 + 46.4 * a + 16
    den = 4 * (a + 4)
    Cf = num / den
    Cfp = ((2 * np.pi**2 * a + 46.4) * den - num * 4) / den**2   # d(u/v) = (u'v - uv')/v^2
    return Cf - a * Cfp / 2


def check_spd(P, G, K, n_probe=5, seed=0):
    """
    Verifies that the compliance operator C = diag(C_fib) + alpha_hat*C0 on the INITIAL active set is
    symmetric positive definite.  Because every later attached set gives a principal submatrix, Cauchy
    interlacing guarantees lambda_min(C_sub) >= lambda_min(C): one check certifies the whole simulation.
    Returns lambda_min (Lanczos estimate in FFT mode, exact in matrix mode).
    """
    from scipy.sparse.linalg import LinearOperator, eigsh
    idx = np.flatnonzero(G['mask_active']); n = len(idx)
    if P['method'].lower() == 'matrix':
        C = K['C_matrix']
        asym = np.max(np.abs(C - C.T))
        lam = np.linalg.eigvalsh(C)[0]
    else:
        def A_fun(f):
            F = np.zeros(G['N_grid']); F[idx] = f
            return (K['alpha_hat'] * bl_apply_fft(F, G, K) + K['C_fib'] * F)[idx]
        A = LinearOperator((n, n), matvec=A_fun, dtype=float)
        rng = np.random.default_rng(seed)
        asym = 0.0
        for _ in range(n_probe):                      # x'Ay - y'Ax = 0 for a symmetric operator
            x, y = rng.standard_normal(n), rng.standard_normal(n)
            asym = max(asym, abs(x @ A_fun(y) - y @ A_fun(x)) / (np.linalg.norm(x) * np.linalg.norm(y)))
        lam = eigsh(A, k=1, which='SA', tol=1e-6, return_eigenvectors=False)[0]
    ok = (asym < 1e-9) and (lam > 0)
    print(f"SPD check: asymmetry {asym:.1e}, lambda_min = {lam:.4g} -> {'OK' if ok else 'FAILED'}")
    if not ok:
        raise RuntimeError("Compliance operator is not symmetric positive definite: PCG/Cholesky not applicable.")
    return lam


if __name__ == '__main__':
    main()
