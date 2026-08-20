import numpy as np
from scipy.optimize import fsolve
from modules.geometry import geometry
from modules.kernel import kernel
from modules.solver import solver
from modules.output import output

def beta_fun(a):
    """
    Helper function to calculate the beta-alpha relation.

    Args:
        a (float or np.ndarray): Alpha value(s).

    Returns:
        float or np.ndarray: Beta value(s).
    """
    # Approx function c(alpha) from Long et al. (2008)
    num = np.pi**2 * a**2 + 46.4 * a + 16
    den = 4 * (a + 4)
    Cf = num / den

    # Derivative c'(alpha)
    # D(u/v) = (u'v - uv')/v^2
    num_p = 2 * np.pi**2 * a + 46.4
    den_p = 4
    Cfp = (num_p * den - num * den_p) / (den**2)

    # Beta formula: beta = c - (alpha/2)*c'
    b = Cf - a * Cfp / 2

    return b

def run_simulation(P):
    """
    Runs the fibrillar adhesive simulation with the given parameters.

    Args:
        P (dict): A dictionary containing the simulation parameters.

    Returns:
        tuple: A tuple containing the simulation results (G, S) or (None, None) if the defect is too large.
    """

    # =========================================================================
    # 1.2. SETUP (Derived physics)
    # =========================================================================
    # Enforce physical consistency: RBL and beta=1 are the same state
    if P.get('RBL', False):
        P['beta_target'] = 1.0

    # Calculate alpha from target beta
    if P['beta_target'] == 1.0:
        P['alpha'] = 0.0
    else:
        # Solve nonlinear relation beta = f(alpha) using fsolve
        func = lambda x: beta_fun(x) - P['beta_target']
        P['alpha'] = fsolve(func, x0=1.0)[0]

    P['beta'] = beta_fun(P['alpha'])

    # =========================================================================
    # 2. SIMULATION
    # =========================================================================
    print(f"Simulating Beta={P['beta']:.2f} (Alpha={P['alpha']:.2f})...")
    # --- Module 1: GEOMETRY GENERATION ---
    G = geometry(P)

    # --- Module 2: KERNEL CONSTRUCTION ---
    K = kernel(P, G)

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
    P['theta_xz'] = np.deg2rad(0)  # Misalignment angle in radians
    P['theta_yz'] = np.deg2rad(0)  # Misalignment angel in radians
    P['fib_distr'] = "square"  # Lattice type: 'square' or 'triang'
    P['shape'] = "square"       # Adhesive shape: 'circ', 'square'

    # Defect location and size
    P['delta'] = 0.05         # Defect area ratio (Area_defect / Area_total)
    P['r_bar'] = [0,0]        # Defect location [r_x,r_y] (0 = center, 1 = edge)

    # Physical Parameters
    P['d_a'] = 2.5            # Dimensionless fibril spacing
    P['nu'] = 0.5             # Poisson's ratio
    P['f_c'] = -np.inf        # Critical buckling load (0 for ideally slender fibrils, -np.inf for ideally short fibrils (no buckling))
    P['q'] = 1                # Force scale (q=pi*a^2*E/((1-nu^2)*f_max))
    P['GRAD'] = False         # Graded stiffness flag

    # Solver Settings
    P['method'] = "FFT"       # Solver: 'Matrix' or 'FFT'
    P['beta_target'] = 1.1    # Target compliance (beta) # beta=1 means 'RBL' (Rigid Backing Layer)

    G, S = run_simulation(P)

    if G and S:
        output(P, G, S, 'both') # 'plot', 'save' or 'both'


if __name__ == '__main__':
    main()
