import numpy as np

def geometry(P):
    """
    Module 1: Geometry and Topology Engine

    Generates the grid coordinates and topological masks for the adhesive.

    Args:
        P (dict): Configuration dictionary.

    Returns:
        dict: A dictionary 'G' containing coordinates, masks, and grid dimensions.
    """
    G = {}

    # --- 1. Grid inizialization ---
    if P['fib_distr'].lower() == 'triang':
        G['Nx'] = 2*P['n']
        ny = int(np.floor(P['n']*2/np.sqrt(3)))
        G['Ny'] = ny + ny%2
    else:
        G['Nx'] = P['n']
        G['Ny'] = P['n']

    # Generate the raw integer grid of size Nx x Ny
    x_range = np.arange(G['Nx'])
    y_range = np.arange(G['Ny'])
    X_grid, Y_grid = np.meshgrid(x_range, y_range, indexing='xy')

    # --- 2. Mapping to physical coordinates (centered at 0) ---
    X_shift = X_grid - (G['Nx']-1)/2
    Y_shift = Y_grid - (G['Ny']-1)/2
    if P['fib_distr'].lower() == 'triang':
        X = X_shift / 2.0
        Y = Y_shift * (np.sqrt(3) / 2.0)
        mask_lattice_void = (X_grid + Y_grid) % 2 != 0
    else:
        X = X_shift.astype(float)
        Y = Y_shift.astype(float)
        mask_lattice_void = np.zeros_like(X_grid, dtype=bool)

    # Flatten to vectors
    G['coords'] = np.vstack((X.ravel(), Y.ravel())).T
    G['N_grid'] = X.size

    # --- 3. Topological masking ---
    # Lattice mask
    G['mask_lattice_void'] = mask_lattice_void.ravel()

    # Shape mask
    R = P['n'] / 2.0
    shape = P['shape'].lower()
    if shape == 'circ':
        r_sq = G['coords'][:, 0]**2 + G['coords'][:, 1]**2
        G['mask_shape'] = r_sq > R ** 2
    else:  # Square
        G['mask_shape'] = (np.abs(G['coords'][:, 0]) > R) | \
                        (np.abs(G['coords'][:, 1]) > R)

    # Defect mask
    G['mask_defect'] = np.zeros(G['N_grid'], dtype=bool)
    if P['delta'] > 0:
        R_d = np.sqrt(P['delta']) * R
        x_def = P['r_bar'][0] * R
        y_def = P['r_bar'][1] * R

        dist_sq = (G['coords'][:, 0] - x_def)**2 + (G['coords'][:, 1] - y_def)**2
        G['mask_defect'] = dist_sq < R_d**2

    # Combine masks: A point is passive if it's a grid void, outside the shape, or a defect
    G['mask_passive'] = G['mask_lattice_void'] | G['mask_shape'] | G['mask_defect']
    G['mask_active'] = ~G['mask_passive']

    G['N_active'] = np.sum(G['mask_active'])
    print(f"Geometry: {P['fib_distr']} Grid ({G['Nx']}x{G['Ny']}) | Active Fibrils: {G['N_active']}")

    return G
