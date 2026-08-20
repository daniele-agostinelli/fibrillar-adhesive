import os
import datetime
import joblib
import numpy as np
import matplotlib.pyplot as plt

# =========================================================================
# Helper function for topology visualization
# =========================================================================
def _visualize_topology(G):
    """Visualizes the active fibrils vs. defects vs. voids."""
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box')

    # 1. Plot Passive Voids
    if 'mask_lattice_void' in G and np.any(G['mask_lattice_void']):
        coords = G['coords'][G['mask_lattice_void']]
        ax.plot(coords[:, 0], coords[:, 1], '.', color=[0.9, 0.9, 0.9], markersize=4)

    # 2. Plot Shape Boundary
    mask_outside = G['mask_shape'] & ~G['mask_lattice_void']
    if np.any(mask_outside):
        coords = G['coords'][mask_outside]
        ax.plot(coords[:, 0], coords[:, 1], '.', color=[0.7, 0.7, 0.7])

    # 3. Plot Defect Region
    if np.any(G['mask_defect']):
        coords = G['coords'][~mask_outside & G['mask_defect'] & ~G['mask_lattice_void']]
        ax.plot(coords[:, 0], coords[:, 1], 'o', color='r', markerfacecolor='r', markersize=4)

    # 4. Plot Active Fibrils
    if np.any(G['mask_active']):
        coords = G['coords'][G['mask_active']]
        ax.plot(coords[:, 0], coords[:, 1], '.', color='b', markersize=8)

    ax.set_xlabel('X / a')
    ax.set_ylabel('Y / a')

    # Manual legend for cleanliness
    h1 = plt.Line2D([], [], color='b', marker='.', linestyle='None', markersize=10)
    h2 = plt.Line2D([], [], color='r', marker='o', linestyle='None', markerfacecolor='r')
    ax.legend([h1, h2], ['Active Fibril', 'Defect'], loc='best')

# =========================================================================
# Helper function for plotting
# =========================================================================
def _plot_results(P, G, S):
    """Create a figure with simulation results."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Simulation Results')

    # --- Panel 1: Force-displacement curve ---
    ax1.plot(S['u_history'], S['F_history'], '-k', linewidth=2)
    ax1.plot(S['u_at_Fmax'], S['F_max'], 'ro', markerfacecolor='r')
    ax1.text(S['u_at_Fmax'], S['F_max'], f"  F_max={S['F_max']:.2f}", verticalalignment='bottom')

    if P['delta'] == 0 and P['alpha'] > 0:
        F_theory = 1 / np.sqrt(P['beta'])
        ax1.axhline(y=F_theory, color='b', linestyle='--', label=r'Theory ($1/\sqrt{\beta}$)')
        ax1.legend()

    ax1.grid(True)
    ax1.set_xlabel(r'Dimensionless displacement ($u/u_{ref}$)')
    ax1.set_ylabel('Normalized Force (F/(Nf_max))')
    ax1.set_title(rf"Force-Displacement Response ($\delta$={P['delta']:.2f}, $\alpha$={P['alpha']:.2f})")

    # --- Panel 2: Defect map ---
    plt.sca(ax2)  # Set current axis to ax2 for _visualize_topology
    _visualize_topology(G)
    ax2.set_title(f"Adhesive Topology\nShape: {P['shape']} | Defect: {P['delta']*100:.1f}%")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# =========================================================================
# Helper function for data saving
# =========================================================================
def _save_data(P, G, S):
    """Saves simulation data to a file."""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')

    beta_val = P['beta']

    fname = f"Sim_Beta{beta_val:.1f}_Def{P['delta']:.2f}_{timestamp}.joblib"

    if not os.path.exists('results'):
        os.makedirs('results')
    full_path = os.path.join('results', fname)

    G_to_save = G.copy()
    if 'coords' in G_to_save:
        del G_to_save['coords']  # Save space

    Results = {
        'Config': P,
        'Geometry': G_to_save,
        'Simulation': S,
        'Timestamp': timestamp
    }

    joblib.dump(Results, full_path)
    print(f'Output: Data saved to {full_path}')

# =========================================================================
# Main output function
# =========================================================================
def output(P, G, S, mode='both'):
    """
    Module 4: Visualization, Logging, and Data I/O

    Handles result visualization and file saving.

    INPUTS:
       P    : Config dictionary
       G    : Geometry dictionary
       S    : Simulation result dictionary (u_history, F_history, etc.)
       mode (optional) : 'save', 'plot', or 'both' (default)
    """
    print('Output: Simulation Complete.')
    print(f"        Max Normalized Force: {S['F_max']:.4f}")
    print(f"        Displacement at Max:  {S['u_at_Fmax']:.4f}")

    if mode.lower() in ('plot', 'both'):
        _plot_results(P, G, S)

    if mode.lower() in ('save', 'both'):
        _save_data(P, G, S)
