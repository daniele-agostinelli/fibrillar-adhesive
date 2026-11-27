import os
import datetime
import joblib
import numpy as np
import matplotlib.pyplot as plt

# =========================================================================
# Fibril force map (colour map of f_i / f_max at a stored state)
# =========================================================================
SNAP_LABELS = {'early': 'First detachment', 'peak': 'Peak force', 'drop': 'Before force drop'}


def plot_force_map(ax, G, state, title=None, fig=None, cmap='jet', orientation='horizontal', cax=None):
    """
    Colour map of the fibril forces f_i/f_max (0..1) of one stored state S['snap'][key] (needs P['snapshots'] = True).
    Every fibril is a disc of diameter 0.9 d (nearest-neighbour distance = 1 in both lattices).
      colour       : f_i / f_max of the attached fibrils
      light gray   : fibrils of the initial active set that have already detached
      open red     : defect fibrils (removed from the start);  nothing is drawn for lattice voids / outside the patch
    Returns the PolyCollection of the attached fibrils.  If fig is given, a colour bar is added (horizontal, below the
    plot, with its label centered below the ticks; orientation='vertical' puts it on the right). cax: axes to draw the
    colour bar in (default: taken from ax).
    """
    from matplotlib.collections import EllipseCollection
    xy = G['coords']
    att, f = state['att'], state['f']
    detached = G['mask_active'] & ~att
    defect = G['mask_defect'] & ~G['mask_lattice_void'] & ~G['mask_shape']

    def discs(mask, **kw):
        n = int(mask.sum())
        return EllipseCollection(np.full(n, 0.9), np.full(n, 0.9), np.zeros(n), units='xy', offsets=xy[mask],
                                 offset_transform=ax.transData, **kw)

    if detached.any():
        ax.add_collection(discs(detached, facecolors=[[0.82, 0.82, 0.82]], edgecolors='none'))
    if defect.any():
        ax.add_collection(discs(defect, facecolors='none', edgecolors=[[0.85, 0.45, 0.45]], linewidths=0.6))
    col = discs(att, edgecolors='none', cmap=cmap)
    col.set_array(np.clip(f[att], 0.0, 1.0)); col.set_clim(0.0, 1.0)
    ax.add_collection(col)
    pad = 1.0
    ax.set_xlim(xy[~G['mask_lattice_void'] & ~G['mask_shape'], 0].min() - pad, xy[~G['mask_lattice_void'] & ~G['mask_shape'], 0].max() + pad)
    ax.set_ylim(xy[~G['mask_lattice_void'] & ~G['mask_shape'], 1].min() - pad, xy[~G['mask_lattice_void'] & ~G['mask_shape'], 1].max() + pad)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X / d'); ax.set_ylabel('Y / d')
    if title is not None:
        ax.set_title(title, fontsize=10)
    if fig is not None:
        if cax is not None:
            cb = fig.colorbar(col, cax=cax, orientation=orientation)
        elif orientation == 'horizontal':
            cb = fig.colorbar(col, ax=ax, orientation='horizontal', location='bottom', fraction=0.05, pad=0.04, shrink=0.8)
        else:
            cb = fig.colorbar(col, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(r'$f_i / f_{max}$')
    return col


# =========================================================================
# Helper function for topology visualization
# =========================================================================
def _visualize_topology(G, ax=None, legend_below=False):
    """Visualizes the active fibrils vs. defects vs. voids (on the axes ax, default: current axes).
    legend_below = True puts the legend centered below the plot (used by the GUI)."""
    ax = plt.gca() if ax is None else ax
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

    ax.set_xlabel('X / d')
    ax.set_ylabel('Y / d')

    # Manual legend for cleanliness
    handles, labels = [], []
    if np.any(G['mask_active']):
        handles.append(plt.Line2D([], [], color='b', marker='.', linestyle='None', markersize=10)); labels.append('Active fibril')
    if np.any(G['mask_defect']):
        handles.append(plt.Line2D([], [], color='r', marker='o', linestyle='None', markerfacecolor='r')); labels.append('Defect')
    if legend_below:
        ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    else:
        ax.legend(handles, labels, loc='best')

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

    if G['N_active'] == G['N0'] and P['alpha'] > 0 and S.get('Lambda', 0) == 0:   # defect-free, aligned
        F_theory = 1 / np.sqrt(P['beta'])
        ax1.axhline(y=F_theory, color='b', linestyle='--', label=r'Theory ($1/\sqrt{\beta}$)')
        ax1.legend()

    ax1.grid(True)
    ax1.set_xlabel(r'Dimensionless displacement ($u/u_{ref}$)')
    ax1.set_ylabel(r'Normalized force $F/(N_0 f_{max})$')
    ax1.set_title(rf"Force-Displacement Response ($\delta$={P['delta']:.2f}, $\alpha$={P['alpha']:.2f})")

    # --- Panel 2: Defect map ---
    plt.sca(ax2)  # Set current axis to ax2 for _visualize_topology
    _visualize_topology(G)
    ax2.set_title(f"Adhesive Topology\nShape: {P['shape']} | removed fraction: {G['delta_eff']*100:.1f}%")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# =========================================================================
# Helper function for data saving
# =========================================================================
def _save_data(P, G, S):
    """Saves simulation data to a file."""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')

    beta_val = P['beta']
    S = dict(S)   # keep the saved dict independent of the in-memory one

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
    print(f"        (force normalised by N0 = {G['N0']} fibrils; F/(N_active fmax) max = {S['F_history_active'].max():.4f})")

    if mode.lower() in ('plot', 'both'):
        _plot_results(P, G, S)

    if mode.lower() in ('save', 'both'):
        _save_data(P, G, S)
