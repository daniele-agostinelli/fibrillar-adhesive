import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from main import run_simulation, beta_fun, tilt_to_Lambda
from scipy.optimize import brentq
from modules.output import _visualize_topology, plot_force_map, SNAP_LABELS
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter.font as tkfont
import matplotlib
import joblib

class PlotLayout:
    """
    Explicit layout of a figure with ONE (equal-aspect) main axes, optionally with a colour bar or a legend centered
    below it. It is recomputed at every resize of the canvas, from the size in pixels of the figure and the font size,
    so the plot always fits the available area (margins for ticks/labels/title, plot as large as possible, colour bar
    or legend attached to the plot, not to the border of the figure). Constrained/tight layout are not used because
    they gave wrong margins when the Tk canvas is resized.
    """
    def __init__(self, fig):
        self.fig = fig
        self.ax = self.cax = self.legend = None
        self.title_lines = 1
        fig.canvas.mpl_connect('resize_event', lambda event: self.apply())

    def set_content(self, ax, cax=None, legend=None, title_lines=1):
        self.ax, self.cax, self.legend, self.title_lines = ax, cax, legend, title_lines
        self.apply()

    def apply(self):
        ax = self.ax
        if ax is None:
            return
        fig = self.fig
        W, H = fig.bbox.width, fig.bbox.height
        u = matplotlib.rcParams['font.size'] * fig.dpi / 72.0          # 1 em in pixels
        left, right = 6.2 * u, 1.5 * u
        top = (1.8 * self.title_lines + 0.8) * u
        axis_txt = 3.8 * u                                              # tick labels + axis label below the plot
        extra = 5.0 * u if self.cax is not None else (2.4 * u if self.legend is not None else 0.6 * u)
        bottom = axis_txt + extra
        w = max(W - left - right, 20.0); h = max(H - top - bottom, 20.0)
        ax.set_position([left / W, bottom / H, w / W, h / H])
        ax.apply_aspect()                                               # equal aspect: actual (shrunk) position
        pos = ax.get_position()
        xc = pos.x0 + pos.width / 2
        if self.cax is not None:                                        # horizontal colour bar below the plot
            self.cax.set_position([pos.x0 + 0.1 * pos.width, pos.y0 - (axis_txt + 0.8 * u + 1.0 * u) / H,
                                   0.8 * pos.width, 1.0 * u / H])
        if self.legend is not None:                                     # legend centered below the plot
            self.legend.set_loc('upper center')
            self.legend.set_bbox_to_anchor((xc, pos.y0 - 3.8 * u / H), transform=fig.transFigure)


class MainApplication(tk.Frame):
    INFO_WIDTH = 390            # pixels of the boxes with the derived ("Equivalent") values
    PLOT_SIZE = (520, 520)      # minimum / initial size (pixels) requested by the plot area; it then follows the window

    def __init__(self, parent, *args, **kwargs):
        tk.Frame.__init__(self, parent, *args, **kwargs)
        self.parent = parent
        parent.title("Fibrillar Adhesive Simulation")
        # compact entry fields (the default width of 20 characters makes the input columns unnecessarily wide)
        parent.option_add("*TEntry.width", 12)
        parent.option_add("*TCombobox.width", 12)

        # Three columns: [geometry, defect, other parameters, solver] [backing layer, misalignment] [results]
        # The two input columns live in a SCROLLABLE area (so that the window fits small screens); the Run button is
        # outside of it (always visible, row 1).
        self.ctrl_outer = ttk.Frame(self)
        self.ctrl_outer.grid(row=0, column=0, columnspan=2, sticky="ns")
        self.ctrl_canvas = tk.Canvas(self.ctrl_outer, highlightthickness=0, borderwidth=0, width=1, height=1)
        self.ctrl_scroll = ttk.Scrollbar(self.ctrl_outer, orient="vertical", command=self.ctrl_canvas.yview)
        self.ctrl_canvas.configure(yscrollcommand=self.ctrl_scroll.set)
        self.ctrl_scroll.pack(side="right", fill="y")
        self.ctrl_canvas.pack(side="left", fill="both", expand=True)
        self.ctrl_inner = ttk.Frame(self.ctrl_canvas)
        self.ctrl_window = self.ctrl_canvas.create_window((0, 0), window=self.ctrl_inner, anchor="nw")
        self.ctrl_inner.bind("<Configure>", self._on_controls_resize)
        self._bind_mousewheel()
        self.left = ttk.Frame(self.ctrl_inner); self.left.grid(row=0, column=0, sticky="n")
        self.mid = ttk.Frame(self.ctrl_inner); self.mid.grid(row=0, column=1, sticky="n")

        self.geometry_frame = ttk.LabelFrame(self.left, text="Geometry")
        self.geometry_frame.grid(row=0, column=0, padx=10, pady=5, sticky="ew")
        self.create_geometry_widgets()

        self.defect_frame = ttk.LabelFrame(self.left, text="Defect")
        self.defect_frame.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        self.create_defect_widgets()

        self.physical_params_frame = ttk.LabelFrame(self.left, text="Other physical parameters")
        self.physical_params_frame.grid(row=2, column=0, padx=10, pady=5, sticky="ew")
        self.create_physical_params_widgets()

        self.solver_frame = ttk.LabelFrame(self.left, text="Solver Settings")
        self.solver_frame.grid(row=3, column=0, padx=10, pady=5, sticky="ew")
        self.create_solver_widgets()

        # Run simulation button (outside the scrollable area: always visible)
        self.run_button = ttk.Button(self, text="Run Simulation", command=self.run_simulation)
        self.run_button.grid(row=1, column=0, columnspan=2, padx=10, pady=8)

        self._updating = False          # guards the live refresh of the derived values
        self.backing_frame = ttk.LabelFrame(self.mid, text="Backing layer")
        self.backing_frame.grid(row=0, column=0, padx=10, pady=5, sticky="ew")
        self.create_backing_widgets()

        self.tilt_frame = ttk.LabelFrame(self.mid, text="Misalignment of the loading")
        self.tilt_frame.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        self.create_tilt_widgets()

        # Size requested by the plot area: as large as the screen allows (small screens, e.g. 1440x900 laptops, get a
        # smaller plot; the plot area then follows the window anyway)
        self.update_idletasks()
        ctrl_w = self.ctrl_inner.winfo_reqwidth() + 25
        pw = int(min(560, max(360, self.winfo_screenwidth() - ctrl_w - 140)))
        ph = int(min(pw, max(360, self.winfo_screenheight() - 330)))
        self.PLOT_SIZE = (pw, ph)

        # Results column: tabs + save buttons below them. The tab area follows the size of the window (all the extra
        # width and height goes to it, the figures are redrawn to fill it); the size REQUESTED by the tabs is the same
        # whatever their content, so the window does not change size when the tabs are filled.
        self.right = ttk.Frame(self); self.right.grid(row=0, column=2, sticky="nsew")
        self.columnconfigure(2, weight=1); self.rowconfigure(0, weight=1)
        self.right.columnconfigure(0, weight=1); self.right.rowconfigure(0, weight=1)
        self.results_notebook = ttk.Notebook(self.right)
        self.results_notebook.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        self.plot_tab = ttk.Frame(self.results_notebook)
        self.plot2_tab = ttk.Frame(self.results_notebook)
        self.map_tab = ttk.Frame(self.results_notebook)
        self.summary_tab = ttk.Frame(self.results_notebook)

        self.results_notebook.add(self.plot2_tab, text="Adhesive topology")
        self.results_notebook.add(self.plot_tab, text="Response curve")
        self.results_notebook.add(self.map_tab, text="Force maps")
        self.results_notebook.add(self.summary_tab, text="Summary")
        self.create_force_map_widgets()
        for tab in (self.plot_tab, self.plot2_tab):     # empty placeholders of the same requested size as the filled tabs
            ph = ttk.Frame(tab, width=self.PLOT_SIZE[0], height=self.PLOT_SIZE[1])
            ph.pack(side=tk.TOP, fill=tk.BOTH, expand=1); ph.pack_propagate(False)

        # Text widget for summary
        summary_box = ttk.Frame(self.summary_tab, width=self.PLOT_SIZE[0], height=self.PLOT_SIZE[1])
        summary_box.pack(fill="both", expand=True)
        summary_box.pack_propagate(False)
        self.summary_text = tk.Text(summary_box, wrap="word", height=10, width=40)
        self.summary_text.pack(padx=10, pady=10, fill="both", expand=True)

        # Save buttons
        self.save_frame = ttk.Frame(self.right)
        self.save_frame.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="w")

        self.save_sim_button = ttk.Button(self.save_frame, text="Save Simulation", command=self.save_simulation)
        self.save_sim_button.pack(side="left", padx=5)

        self.save_plot_button = ttk.Button(self.save_frame, text="Save Plot", command=self.save_plot)
        self.save_plot_button.pack(side="left", padx=5)

        self._setup_traces()
        self._apply_bl_state()
        self._apply_tilt_state()
        self._update_derived()

    def save_simulation(self):
        if not hasattr(self, 'G') or not hasattr(self, 'S'):
            messagebox.showwarning("No Data", "No simulation data to save. Please run a simulation first.")
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".joblib",
            filetypes=[("Joblib files", "*.joblib"), ("All files", "*.*")],
            title="Save Simulation Data"
        )
        if filepath:
            data_to_save = {'Config':self.P, 'Geometry': self.G, 'Simulation': self.S}
            joblib.dump(data_to_save, filepath)
            messagebox.showinfo("Save Successful", f"Simulation data saved to {filepath}")

    def save_plot(self):
        if not hasattr(self, 'fig'):
            messagebox.showwarning("No Plot", "No plot to save. Please run a simulation first.")
            return
        # save the figure of the visible tab
        tab = self.results_notebook.select()
        fig_to_save = self.fig
        if tab == str(self.plot2_tab) and hasattr(self, 'fig2'):
            fig_to_save = self.fig2
        elif tab == str(self.map_tab):
            fig_to_save = self.map_fig

        filepath = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")],
            title="Save Plot"
        )
        if filepath:
            fig_to_save.savefig(filepath, dpi=200, bbox_inches='tight')
            messagebox.showinfo("Save Successful", f"Plot saved to {filepath}")

    def validate_entries(self):
        """Validates all the user inputs (only the fields of the selected input modes)."""
        try:
            # Geometry
            n = int(self.n_var.get())
            if n <= 0:
                raise ValueError("n must be positive.")

            # Defect validation
            delta = float(self.delta_var.get())
            if delta < 0:
                raise ValueError("delta must be non-negative.")
            float(self.rx_bar_var.get())
            float(self.ry_bar_var.get())

            # Other physical parameters
            d_a = float(self.d_a_var.get())
            if d_a < 2:
                raise ValueError("d_a must be >= 2.")
            fc_val = self.f_c_var.get()
            if fc_val.lower() != "-inf":
                float(fc_val)

            # Backing layer
            if not self.rbl_var.get():
                nu = float(self.nu_var.get())
                if not 0 <= nu < 0.5 + 1e-12:
                    raise ValueError("nu must lie in [0, 0.5].")
                if self.bl_mode_var.get() == 'beta':
                    bmax = beta_fun(100.0)
                    if not 1 <= float(self.beta_target_var.get()) <= bmax:
                        raise ValueError(f"beta must lie in [1, {bmax:.0f}].")
                elif not 0 <= float(self.alpha_var.get()) <= 100:
                    raise ValueError("alpha must lie in [0, 100].")

            # Misalignment
            if self.tilt_mode_var.get() == 'Lambda':
                float(self.lam_xz_var.get()); float(self.lam_yz_var.get())
            else:
                thx, thy = float(self.th_xz_var.get()), float(self.th_yz_var.get())
                if not (abs(thx) < 90 and abs(thy) < 90):
                    raise ValueError("The misalignment angles must lie in (-90, 90) degrees.")
                if (thx != 0 or thy != 0) and not float(self.s_var.get()) > 0:
                    raise ValueError("s = a/u_ref must be positive when an angle is non-zero.")

            # Solver settings
            if self.method_var.get() == "FFT":
                if not 0 < float(self.pcg_rtol_var.get()) < 1:
                    raise ValueError("The PCG tolerance must lie in (0, 1).")
                it = float(self.pcg_maxiter_var.get())
                if it < 1 or it != int(it):
                    raise ValueError("The maximum number of PCG iterations must be a positive integer.")
            if float(self.tol_event_var.get()) < 0:
                raise ValueError("The event tolerance must be non-negative.")
            if self.grad_var.get() and not 0 < float(self.grad_cmin_var.get()) <= 1:
                raise ValueError("The minimum E_f/E_i must lie in (0, 1].")

            # Automatic solver selection
            if n > 50 and self.method_var.get() != "FFT":
                self.method_var.set("FFT")
                tk.messagebox.showinfo("Solver Changed", "For n > 50, the solver has been automatically set to FFT for performance reasons.")

        except ValueError as e:
            tk.messagebox.showerror("Invalid Input", f"Error: {e}\nPlease check your inputs.")
            return False
        return True

    def run_simulation(self):
        if self.validate_entries():
            self.P = {
                'n': int(self.n_var.get()),
                'fib_distr': self.fib_distr_var.get(),
                'shape': self.shape_var.get(),
                'delta': float(self.delta_var.get()),
                'r_bar': [float(self.rx_bar_var.get()), float(self.ry_bar_var.get())],
                'd_a': float(self.d_a_var.get()),
                'nu': float(self.nu_var.get()) if not self.rbl_var.get() else 0.5,   # irrelevant for RBL
                'f_c': -np.inf if self.f_c_var.get().lower() == '-inf' else float(self.f_c_var.get()),
                'RBL': self.rbl_var.get(),
                'GRAD': self.grad_var.get(),
                'method': self.method_var.get(),
                'avalanche': self.avalanche_var.get(),
                'tol_event': float(self.tol_event_var.get()),
                'check_spd': self.check_spd_var.get(),
                'pcg_rtol': float(self.pcg_rtol_var.get()),
                'pcg_maxiter': int(float(self.pcg_maxiter_var.get())),
                'GRAD_Cmin': float(self.grad_cmin_var.get()),
                'GRAD_clip': self.grad_clip_var.get(),
                'snapshots': True,          # store the fibril force fields for the "Force maps" tab
                # backing layer: only the selected input is passed (the other one is derived)
                'BL_input': self.bl_mode_var.get(),
            }
            if self.bl_mode_var.get() == 'beta':
                self.P['beta_target'] = 1.0 if self.rbl_var.get() else float(self.beta_target_var.get())
            else:
                self.P['alpha'] = 0.0 if self.rbl_var.get() else float(self.alpha_var.get())
            # misalignment: only the selected input is passed (Lambda is derived from angles and s otherwise)
            self.P['tilt_input'] = self.tilt_mode_var.get()
            if self.tilt_mode_var.get() == 'Lambda':
                self.P['Lambda_xz'] = float(self.lam_xz_var.get())
                self.P['Lambda_yz'] = float(self.lam_yz_var.get())
            else:
                self.P['theta_xz_deg'] = float(self.th_xz_var.get())
                self.P['theta_yz_deg'] = float(self.th_yz_var.get())
                if self.P['theta_xz_deg'] != 0 or self.P['theta_yz_deg'] != 0:
                    self.P['s'] = float(self.s_var.get())
            try:
                self.G, self.S = run_simulation(self.P)
            except (ValueError, RuntimeError) as e:     # e.g. infeasible graded stiffness
                messagebox.showerror("Simulation error", str(e))
                return
            if self.G is not None and self.S is not None:
                messagebox.showinfo("Simulation Complete", "The simulation has finished successfully.")
                self.display_results()
            else:
                messagebox.showwarning("Simulation Warning", "Defect is too large; no active fibrils remaining.")

    def display_results(self):
        # Clear previous results
        for widget in self.plot_tab.winfo_children():
            widget.destroy()
        for widget in self.plot2_tab.winfo_children():
            widget.destroy()
        self.summary_text.delete('1.0', tk.END)

        # Display force-displacement curve
        self.fig = Figure(figsize=(6, 6), dpi=100)
        ax = self.fig.add_subplot(111)
        ax.plot(self.S['u_history'], self.S['F_history'])
        ax.set_xlabel("Dimensionless Displacement")
        ax.set_ylabel("Dimensionless Force")
        ax.set_title("Force-Displacement Curve")
        for key, (mk, col) in self.MAP_MARKERS.items():       # states shown in the "Force maps" tab
            st = self.S.get('snap', {}).get(key)
            if st is not None:
                ax.plot(st['u'], st['F'], mk, color=col, markersize=7, markeredgecolor='k', label=SNAP_LABELS[key])
        ax.legend(loc='best', fontsize=8)

        self._embed_canvas(self.fig, self.plot_tab)
        self.curve_layout = PlotLayout(self.fig)
        self.curve_layout.set_content(ax, title_lines=1)

        # Display initial state of adhesive
        self.fig2 = Figure(figsize=(6, 6), dpi=100)
        ax2 = self.fig2.add_subplot(111)
        _visualize_topology(self.G, ax=ax2, legend_below=True)
        ax2.set_title(f"Adhesive Topology\nShape: {self.P['shape']} | Defect: {self.G['delta_eff'] * 100:.1f}%")
        self._embed_canvas(self.fig2, self.plot2_tab)
        self.topo_layout = PlotLayout(self.fig2)
        self.topo_layout.set_content(ax2, legend=ax2.get_legend(), title_lines=2)

        # Display summary
        summary = (
            f"Maximum Dimensionless Force (F/(N0 fmax)): {np.max(self.S['F_history']):.4f}\n"
            f"Displacement at Max Force: {self.S['u_history'][np.argmax(self.S['F_history'])]:.4f}\n"
            f"Removed fraction delta_eff: {self.G['delta_eff']:.4f}\n"
            f"Backing layer: beta = {self.P['beta']:.4g}, alpha = {self.P['alpha']:.4g}"
            f"{' (rigid)' if self.P['RBL'] else ''}\n"
            f"Misalignment Lambda = ({self.P['Lambda_xz']:.4g}, {self.P['Lambda_yz']:.4g}), |Lambda| = {self.S['Lambda']:.3g}\n"
            f"Buckling bound violated: {self.S['cap_active']}"
            + (f"\nPCG: mean {np.mean(self.S['pcg_iters']):.1f} iterations, {self.S['pcg_failures']} non-converged solves"
               if len(self.S.get('pcg_iters', [])) else "")
        )
        self.summary_text.insert(tk.END, summary)

        # Display the fibril force maps
        self.update_force_map()

    # ------------------------------------------------------------------
    # "Force maps" tab: colour map of f_i/f_max at one of three stored states
    # ------------------------------------------------------------------
    MAP_MARKERS = {'early': ('o', 'tab:green'), 'peak': ('D', 'tab:red'), 'drop': ('s', 'tab:blue')}

    def create_force_map_widgets(self):
        top = ttk.LabelFrame(self.map_tab, text="State to display")
        top.pack(side=tk.TOP, fill="x", padx=10, pady=(10, 0))
        self.map_state_var = tk.StringVar(value="peak")
        for i, key in enumerate(('early', 'peak', 'drop')):
            ttk.Radiobutton(top, text=f"{i + 1}) {SNAP_LABELS[key].lower()}", variable=self.map_state_var, value=key,
                            command=self.update_force_map).grid(row=0, column=i, sticky="w", padx=4, pady=4)
        self.map_info = ttk.Label(self.map_tab, text="Run a simulation to display the force maps.", foreground="gray40",
                                  width=52, anchor="w", font=("TkDefaultFont", 8))      # fixed width: the text length does not change the window
        self.map_info.pack(side=tk.TOP, anchor="w", padx=12, pady=(4, 0))
        self.map_fig = Figure(figsize=(6, 6), dpi=100)
        self.map_canvas = self._embed_canvas(self.map_fig, self.map_tab, dh=70)
        self.map_layout = PlotLayout(self.map_fig)

    def update_force_map(self):
        """Redraws the force map of the selected state (first detachment / peak force / before the largest force drop)."""
        self.map_fig.clf()
        ax = self.map_fig.add_subplot(111)
        key = self.map_state_var.get()
        snap = getattr(self, 'S', None) and self.S.get('snap', {}).get(key)
        if not snap:
            self.map_layout.set_content(ax)
            ax.text(0.5, 0.5, "No data for this state", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.map_info.config(text="No data for this state." if hasattr(self, 'S') else
                                 "Run a simulation to display the force maps.")
        else:
            n_att = int(snap['att'].sum())
            cax = self.map_fig.add_axes([0.1, 0.05, 0.8, 0.03])          # horizontal color bar, placed by PlotLayout
            plot_force_map(ax, self.G, snap, title=SNAP_LABELS[key], fig=self.map_fig, cax=cax)
            self.map_layout.set_content(ax, cax=cax, title_lines=1)
            self.map_info.config(text=f"u0/u_ref = {snap['u']:.4f} | F/(N0 f_max) = {snap['F']:.4f} | "
                                      f"attached: {n_att}/{self.G['N_active']}")
        self.map_canvas.draw()

    def create_geometry_widgets(self):
        # Fibrils along diameter (n)
        ttk.Label(self.geometry_frame, text="Fibrils along diameter (n):").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.n_var = tk.StringVar(value="20")
        ttk.Entry(self.geometry_frame, textvariable=self.n_var).grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        # Lattice type (fib_distr)
        ttk.Label(self.geometry_frame, text="Lattice type:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        self.fib_distr_var = tk.StringVar(value="triang")
        ttk.Combobox(self.geometry_frame, textvariable=self.fib_distr_var, values=["triang", "square"]).grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        # Adhesive shape (shape)
        ttk.Label(self.geometry_frame, text="Adhesive shape:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        self.shape_var = tk.StringVar(value="circ")

        # Bind the combobox to update defect UI state
        shape_combo = ttk.Combobox(self.geometry_frame, textvariable=self.shape_var, values=["circ", "square"])
        shape_combo.grid(row=2, column=1, sticky="ew", padx=5, pady=5)
        shape_combo.bind("<<ComboboxSelected>>", lambda e: self.update_defect_ui_state())
        #ttk.Combobox(self.geometry_frame, textvariable=self.shape_var, values=["circ", "square"]).grid(row=4, column=1, sticky="ew", padx=5, pady=5)

    def create_defect_widgets(self):
        # Defect area ratio (delta)
        ttk.Label(self.defect_frame, text="Defect area ratio (0-1):").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.delta_var = tk.StringVar(value="0.1")
        ttk.Entry(self.defect_frame, textvariable=self.delta_var).grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        # Defect X location (rx_bar)
        ttk.Label(self.defect_frame, text="Defect X location rx (0-1):").grid(row=1, column=0, sticky="w", padx=5,pady=5)
        self.rx_bar_var = tk.StringVar(value="1")
        self.rx_entry = ttk.Entry(self.defect_frame, textvariable=self.rx_bar_var)
        self.rx_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        # Defect Y location (ry_bar)
        ttk.Label(self.defect_frame, text="Defect Y location ry (0-1):").grid(row=2, column=0, sticky="w", padx=5,pady=5)
        self.ry_bar_var = tk.StringVar(value="0")
        self.ry_entry = ttk.Entry(self.defect_frame, textvariable=self.ry_bar_var)
        self.ry_entry.grid(row=2, column=1, sticky="ew", padx=5, pady=5)

        # Apply initial state on startup
        self.update_defect_ui_state()

    # ------------------------------------------------------------------
    # Guided input modes (backing layer: beta | alpha ; misalignment: Lambda | angles + s)
    # Only the fields of the selected mode are editable; the others are disabled and show the equivalent derived
    # values (so the two descriptions can never contradict each other).
    # ------------------------------------------------------------------
    def _hint(self, frame, row, text):
        lab = ttk.Label(frame, text=text, foreground="gray40", wraplength=340, justify="left",
                        font=("TkDefaultFont", 8))
        lab.grid(row=row, column=0, columnspan=2, sticky="w", padx=22, pady=(0, 4))
        return lab

    # ------------------------------------------------------------------
    # Scrollable input area
    # ------------------------------------------------------------------
    def _on_controls_resize(self, event=None):
        """Keeps the scroll region equal to the content and sizes the visible part: full content width, and the full
        content height if it fits on the screen (otherwise the area scrolls)."""
        c = self.ctrl_canvas
        c.configure(scrollregion=c.bbox("all"))
        w, h = self.ctrl_inner.winfo_reqwidth(), self.ctrl_inner.winfo_reqheight()
        screen_h = self.winfo_screenheight()
        max_h = max(300, screen_h - 190)           # room for the title/menu bar, dock, Run button and margins
        c.configure(width=w, height=min(h, max_h))
        if h <= max_h:
            self.ctrl_canvas.yview_moveto(0)

    def _bind_mousewheel(self):
        """Mouse wheel / trackpad scrolling of the input area while the pointer is over it."""
        def on_wheel(event):
            if self.ctrl_inner.winfo_reqheight() <= self.ctrl_canvas.winfo_height():
                return
            if event.num == 4:      delta = -1                      # Linux, wheel up
            elif event.num == 5:    delta = 1                       # Linux, wheel down
            else:                   delta = -1 if event.delta > 0 else 1   # Windows / macOS
            self.ctrl_canvas.yview_scroll(delta, "units")
        def enter(_):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.ctrl_canvas.bind_all(seq, on_wheel)
        def leave(_):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.ctrl_canvas.unbind_all(seq)
        self.ctrl_outer.bind("<Enter>", enter)
        self.ctrl_outer.bind("<Leave>", leave)

    def _embed_canvas(self, fig, master, dh=0):
        """Puts a matplotlib figure in `master`. The figure fills all the space available to the tab, but the size
        REQUESTED by the tab is a constant (PLOT_SIZE): matplotlib's Tk canvas resets its requested size to its current
        size, which would otherwise make the window grow every time a tab is drawn."""
        box = ttk.Frame(master, width=self.PLOT_SIZE[0], height=self.PLOT_SIZE[1] - dh)
        box.pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        box.pack_propagate(False)
        canvas = FigureCanvasTkAgg(fig, master=box)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        canvas.draw()
        return canvas

    def _info_box(self, frame, row, lines=3):
        """Label for the derived ('Equivalent') values in a box of FIXED size, so that a longer text wraps inside the
        reserved space (width x `lines` text lines) instead of resizing the columns of the window."""
        font = ("TkDefaultFont", 9)
        line_h = tkfont.Font(font=font).metrics("linespace")
        box = ttk.Frame(frame, width=self.INFO_WIDTH, height=lines * line_h + 4)
        box.grid(row=row, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 5))
        box.grid_propagate(False)      # the box keeps its size, whatever the text length
        box.pack_propagate(False)
        lab = ttk.Label(box, text="", foreground="navy", wraplength=self.INFO_WIDTH - 6, justify="left", font=font)
        lab.pack(side="top", anchor="nw")
        return lab

    def _setup_traces(self):
        for var in (self.n_var, self.d_a_var, self.beta_target_var, self.alpha_var, self.lam_xz_var, self.lam_yz_var,
                    self.th_xz_var, self.th_yz_var, self.s_var, self.fib_distr_var):
            var.trace_add("write", lambda *a: self._update_derived())

    def _apply_bl_state(self):
        rbl, mode = self.rbl_var.get(), self.bl_mode_var.get()
        self.beta_entry.config(state="normal" if (mode == "beta" and not rbl) else "disabled")
        self.alpha_entry.config(state="normal" if (mode == "alpha" and not rbl) else "disabled")
        self.nu_entry.config(state="disabled" if rbl else "normal")
        self._update_derived()

    def _apply_tilt_state(self):
        lam = self.tilt_mode_var.get() == "Lambda"
        for e in (self.lam_xz_entry, self.lam_yz_entry):
            e.config(state="normal" if lam else "disabled")
        for e in (self.th_xz_entry, self.th_yz_entry, self.s_entry):
            e.config(state="disabled" if lam else "normal")
        self._update_derived()

    def _toggle_rbl(self):
        """RBL is a state (alpha = 0, beta = 1), not an extra parameter: it fixes the backing-layer input and makes
        nu irrelevant. The misalignment Lambda and the graded stiffness are independent of it (grading then only
        compensates the misalignment)."""
        if self.rbl_var.get():
            self.beta_target_var.set("1.0")
            self.alpha_var.set("0")
        elif self.bl_mode_var.get() == "beta":      # leave RBL: restore a small finite compliance
            self.beta_target_var.set("1.1")
        else:
            self.alpha_var.set("0.1")
        self._apply_bl_state()

    def _on_bl_entry(self, event=None):
        """Triggers RBL when the user finishes typing beta = 1 or alpha = 0."""
        try:
            if self.bl_mode_var.get() == "beta":
                rigid = abs(float(self.beta_target_var.get()) - 1.0) < 1e-9
            else:
                rigid = abs(float(self.alpha_var.get())) < 1e-12
            if rigid and not self.rbl_var.get():
                self.rbl_var.set(True)
                self._toggle_rbl()
        except ValueError:
            pass

    def _derive_bl(self):
        """(alpha, beta) from the selected backing-layer input, or None if the input is invalid."""
        if self.rbl_var.get():
            return 0.0, 1.0
        if self.bl_mode_var.get() == "beta":
            b = float(self.beta_target_var.get())
            if not 1 <= b <= beta_fun(100.0):
                return None
            return (0.0 if abs(b - 1) < 1e-12 else brentq(lambda x: beta_fun(x) - b, 0.0, 100.0)), b
        a = float(self.alpha_var.get())
        if not 0 <= a <= 100:
            return None
        return a, float(beta_fun(a))

    def _derive_tilt(self):
        """(Lambda_xz, Lambda_yz, theta_xz_deg or None, theta_yz_deg or None) from the selected misalignment input."""
        d_a = float(self.d_a_var.get())
        try:
            s = float(self.s_var.get())
            s = s if s > 0 else None
        except ValueError:
            s = None
        if self.tilt_mode_var.get() == "Lambda":
            lx, ly = float(self.lam_xz_var.get()), float(self.lam_yz_var.get())
            if s is None:
                return lx, ly, None, None
            return lx, ly, np.degrees(np.arctan(lx / (d_a * s))), np.degrees(np.arctan(ly / (d_a * s)))
        thx, thy = float(self.th_xz_var.get()), float(self.th_yz_var.get())
        if thx == 0 and thy == 0:
            return 0.0, 0.0, thx, thy
        if s is None or not (abs(thx) < 90 and abs(thy) < 90):
            return None
        lx, ly = tilt_to_Lambda(d_a, s, np.tan(np.radians(thx)), np.tan(np.radians(thy)))
        return lx, ly, thx, thy

    def _update_derived(self):
        """Refreshes the derived values (disabled fields and the blue information lines)."""
        if self._updating or not hasattr(self, "tilt_info"):
            return
        self._updating = True
        try:
            # ---- backing layer ----
            try:
                r = self._derive_bl()
            except ValueError:
                r = None
            if r is None:
                self.bl_info.config(text="Equivalent: — (check the input)")
            else:
                alpha, beta = r
                if self.rbl_var.get():
                    self.bl_info.config(text="Rigid backing layer: α = 0, β = 1 (ν irrelevant)")
                else:
                    self.bl_info.config(text=f"Equivalent: α = {alpha:.4g},  β = {beta:.4g}")
                if self.bl_mode_var.get() == "beta":
                    self.alpha_var.set(f"{alpha:.10g}")
                else:
                    self.beta_target_var.set(f"{beta:.10g}")
            # ---- misalignment ----
            try:
                t = self._derive_tilt()
            except (ValueError, ZeroDivisionError):
                t = None
            if t is None:
                self.tilt_info.config(text="Equivalent: — (check the input; s > 0 is needed if an angle is non-zero)")
            else:
                lx, ly, thx, thy = t
                lam = float(np.hypot(lx, ly))
                try:
                    ntxt = f",  n|Λ| = {int(self.n_var.get()) * lam:.4g} across the patch"
                except ValueError:
                    ntxt = ""
                if self.tilt_mode_var.get() == "angles":
                    self.lam_xz_var.set(f"{lx:.10g}"); self.lam_yz_var.set(f"{ly:.10g}")
                    self.tilt_info.config(text=f"Equivalent: Λ = ({lx:.4g}, {ly:.4g}),  |Λ| = {lam:.4g}{ntxt}")
                else:
                    if thx is not None:
                        self.th_xz_var.set(f"{thx:.10g}"); self.th_yz_var.set(f"{thy:.10g}")
                        self.tilt_info.config(text=f"|Λ| = {lam:.4g}{ntxt};  equivalent angles for s = {float(self.s_var.get()):.4g}: "
                                                   f"({thx:.4g}°, {thy:.4g}°)")
                    else:
                        self.tilt_info.config(text=f"|Λ| = {lam:.4g}{ntxt}")
        finally:
            self._updating = False

    def create_backing_widgets(self):
        f = self.backing_frame
        f.columnconfigure(1, weight=1)
        self.bl_mode_var = tk.StringVar(value="beta")
        self.beta_target_var = tk.StringVar(value="1.1")
        self.alpha_var = tk.StringVar(value="0.1")
        self.nu_var = tk.StringVar(value="0.5")
        self.rbl_var = tk.BooleanVar()

        ttk.Radiobutton(f, text="Specify β  (effective compliance of the backing layer)", variable=self.bl_mode_var,
                        value="beta", command=self._apply_bl_state).grid(row=0, column=0, columnspan=2, sticky="w", padx=5, pady=(5, 0))
        ttk.Label(f, text="β  (≥ 1):").grid(row=1, column=0, sticky="w", padx=22, pady=2)
        self.beta_entry = ttk.Entry(f, textvariable=self.beta_target_var)
        self.beta_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=2)
        self.beta_entry.bind("<FocusOut>", self._on_bl_entry)
        self.beta_entry.bind("<Return>", self._on_bl_entry)
        self._hint(f, 2, "β = 1: rigid backing layer. For a defect-free patch the pull-off force scales as β^(-1/2) at large β.")

        ttk.Radiobutton(f, text="Specify α  (fibril-to-backing-layer stiffness ratio)", variable=self.bl_mode_var,
                        value="alpha", command=self._apply_bl_state).grid(row=3, column=0, columnspan=2, sticky="w", padx=5, pady=(5, 0))
        ttk.Label(f, text="α  (≥ 0):").grid(row=4, column=0, sticky="w", padx=22, pady=2)
        self.alpha_entry = ttk.Entry(f, textvariable=self.alpha_var)
        self.alpha_entry.grid(row=4, column=1, sticky="ew", padx=5, pady=2)
        self.alpha_entry.bind("<FocusOut>", self._on_bl_entry)
        self.alpha_entry.bind("<Return>", self._on_bl_entry)
        self._hint(f, 5, "α = (1+ν)(E_f/E)/h̃ · n/(p d̃): fibril modulus E_f over backing-layer modulus E, h̃ = h/a, "
                         "p = 2 (square) or √3 (triang). α → 0: rigid; large α: compliant.")

        ttk.Label(f, text="Poisson's ratio of the backing layer (ν):").grid(row=6, column=0, sticky="w", padx=5, pady=2)
        self.nu_entry = ttk.Entry(f, textvariable=self.nu_var)
        self.nu_entry.grid(row=6, column=1, sticky="ew", padx=5, pady=2)

        ttk.Checkbutton(f, text="Rigid backing layer (E → ∞): forces α = 0, β = 1", variable=self.rbl_var,
                        command=self._toggle_rbl).grid(row=7, column=0, columnspan=2, sticky="w", padx=5, pady=(4, 2))
        self.bl_info = self._info_box(f, 8, lines=2)

    def create_tilt_widgets(self):
        f = self.tilt_frame
        f.columnconfigure(1, weight=1)
        self.tilt_mode_var = tk.StringVar(value="Lambda")
        self.lam_xz_var, self.lam_yz_var = tk.StringVar(value="0"), tk.StringVar(value="0")
        self.th_xz_var, self.th_yz_var = tk.StringVar(value="0"), tk.StringVar(value="0")
        self.s_var = tk.StringVar(value="0.04")

        ttk.Radiobutton(f, text="Specify Λ  (stretch difference between neighboring fibrils)", variable=self.tilt_mode_var,
                        value="Lambda", command=self._apply_tilt_state).grid(row=0, column=0, columnspan=2, sticky="w", padx=5, pady=(5, 0))
        ttk.Label(f, text="Λ_xz  (signed):").grid(row=1, column=0, sticky="w", padx=22, pady=2)
        self.lam_xz_entry = ttk.Entry(f, textvariable=self.lam_xz_var)
        self.lam_xz_entry.grid(row=1, column=1, sticky="ew", padx=5, pady=2)
        ttk.Label(f, text="Λ_yz  (signed):").grid(row=2, column=0, sticky="w", padx=22, pady=2)
        self.lam_yz_entry = ttk.Entry(f, textvariable=self.lam_yz_var)
        self.lam_yz_entry.grid(row=2, column=1, sticky="ew", padx=5, pady=2)
        self._hint(f, 3, "Λ = d̃ s tanθ: difference between the stretch imposed on two neighboring fibrils along x (y), "
                         "in units of the critical fibril stretch u_ref; independent of the patch size. Λ = 0: aligned "
                         "loading. Across a patch of n fibrils the difference is nΛ: fibrils detach progressively "
                         "when nΛ ≳ 1.")

        ttk.Radiobutton(f, text="Specify misalignment angles and s", variable=self.tilt_mode_var,
                        value="angles", command=self._apply_tilt_state).grid(row=4, column=0, columnspan=2, sticky="w", padx=5, pady=(5, 0))
        ttk.Label(f, text="θ_xz  (degrees, signed):").grid(row=5, column=0, sticky="w", padx=22, pady=2)
        self.th_xz_entry = ttk.Entry(f, textvariable=self.th_xz_var)
        self.th_xz_entry.grid(row=5, column=1, sticky="ew", padx=5, pady=2)
        ttk.Label(f, text="θ_yz  (degrees, signed):").grid(row=6, column=0, sticky="w", padx=22, pady=2)
        self.th_yz_entry = ttk.Entry(f, textvariable=self.th_yz_var)
        self.th_yz_entry.grid(row=6, column=1, sticky="ew", padx=5, pady=2)
        ttk.Label(f, text="s = a/u_ref  (> 0):").grid(row=7, column=0, sticky="w", padx=22, pady=2)
        self.s_entry = ttk.Entry(f, textvariable=self.s_var)
        self.s_entry.grid(row=7, column=1, sticky="ew", padx=5, pady=2)
        self._hint(f, 8, "θ_xz (θ_yz): misalignment of the loading in the xz (yz) plane; it makes the imposed stretch vary "
                         "along x (y). s = a/u_ref = π a² E_f/(h̃ f_max) = 1/(h̃ ε_c): fibril radius over its critical "
                         "stretch (not needed if both angles are 0).")
        self.tilt_info = self._info_box(f, 9, lines=3)

    def update_defect_ui_state(self):
        """Disables Y coordinate for circular shape where symmetry holds."""
        if self.shape_var.get() == "circ":
            self.ry_bar_var.set("0")
            self.ry_entry.config(state="disabled")
        else:
            self.ry_entry.config(state="normal")

    def create_physical_params_widgets(self):
        row = 0
        # Dimensionless fibril spacing (d_a)
        ttk.Label(self.physical_params_frame, text="Dimensionless fibril spacing (d/a):").grid(row=row, column=0, sticky="w", padx=5, pady=5)
        self.d_a_var = tk.StringVar(value="2.5")
        ttk.Entry(self.physical_params_frame, textvariable=self.d_a_var).grid(row=row, column=1, sticky="ew", padx=5, pady=5)

        # Critical buckling load (f_c)
        row = row + 1
        ttk.Label(self.physical_params_frame, text="Critical buckling load (f꜀):").grid(row=row, column=0, sticky="w", padx=5, pady=5)
        self.f_c_var = tk.StringVar(value="0") # 0 for ideally slender fibrils, -inf for ideally short fibrils (no buckling)
        ttk.Entry(self.physical_params_frame, textvariable=self.f_c_var).grid(row=row, column=1, sticky="ew", padx=5, pady=5)

        # Graded stiffness (GRAD)
        row = row + 1
        self.grad_var = tk.BooleanVar()
        ttk.Checkbutton(self.physical_params_frame, text="Graded stiffness (GRAD)",
                        variable=self.grad_var).grid(row=row, column=0, columnspan=2, sticky="w", padx=5, pady=5)

    def create_solver_widgets(self):
        f = self.solver_frame
        f.columnconfigure(1, weight=1)
        # Linear solver
        ttk.Label(f, text="Solver method:").grid(row=0, column=0, sticky="w", padx=5, pady=3)
        self.method_var = tk.StringVar(value="FFT")
        ttk.Combobox(f, textvariable=self.method_var, values=["FFT", "Matrix"], state="readonly").grid(
            row=0, column=1, sticky="ew", padx=5, pady=3)
        self._hint(f, 1, "FFT: matrix-free PCG (large n). Matrix: dense matrix + Cholesky.")
        # PCG settings (FFT only)
        ttk.Label(f, text="PCG rel. tolerance:").grid(row=2, column=0, sticky="w", padx=5, pady=3)
        self.pcg_rtol_var = tk.StringVar(value="1e-10")
        self.pcg_rtol_entry = ttk.Entry(f, textvariable=self.pcg_rtol_var)
        self.pcg_rtol_entry.grid(row=2, column=1, sticky="ew", padx=5, pady=3)
        ttk.Label(f, text="PCG max. iterations:").grid(row=3, column=0, sticky="w", padx=5, pady=3)
        self.pcg_maxiter_var = tk.StringVar(value="1000")
        self.pcg_maxiter_entry = ttk.Entry(f, textvariable=self.pcg_maxiter_var)
        self.pcg_maxiter_entry.grid(row=3, column=1, sticky="ew", padx=5, pady=3)
        #self.pcg_hint = self._hint(f, 4, "Stopping tolerance and iteration cap of PCG")

        # Detachment events
        ttk.Label(f, text="Detachment avalanche:").grid(row=4, column=0, sticky="w", padx=5, pady=3)
        self.avalanche_var = tk.StringVar(value="sequential")
        ttk.Combobox(f, textvariable=self.avalanche_var, values=["sequential", "batch"], state="readonly").grid(
            row=4, column=1, sticky="ew", padx=5, pady=3)
        self._hint(f, 5, "sequential: forces are recomputed after each detachment (exact). "
                         "batch: all overloaded fibrils detach at once (faster).")
        ttk.Label(f, text="Event tolerance:").grid(row=6, column=0, sticky="w", padx=5, pady=3)
        self.tol_event_var = tk.StringVar(value="1e-7")
        ttk.Entry(f, textvariable=self.tol_event_var).grid(row=6, column=1, sticky="ew", padx=5, pady=3)
        self._hint(f, 7, "Relative tolerance on f_i ≥ f_max to detect overloaded fibrils (ties).")
        # Graded stiffness feasibility
        ttk.Label(f, text="GRAD: min. E_f/E_i:").grid(row=8, column=0, sticky="w", padx=5, pady=3)
        self.grad_cmin_var = tk.StringVar(value="0.1")
        self.grad_cmin_entry = ttk.Entry(f, textvariable=self.grad_cmin_var)
        self.grad_cmin_entry.grid(row=8, column=1, sticky="ew", padx=5, pady=3)
        self.grad_clip_var = tk.BooleanVar(value=False)
        self.grad_clip_check = ttk.Checkbutton(f, text="GRAD: clip E_f/E_i at this value instead of stopping",
                                               variable=self.grad_clip_var)
        self.grad_clip_check.grid(row=9, column=0, columnspan=2, sticky="w", padx=5, pady=3)
        self._hint(f, 10, "Clipping E_f/E_i makes equal load sharing inexact.")
        # Checks
        self.check_spd_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Check positive definiteness of the compliance operator",
                        variable=self.check_spd_var).grid(row=11, column=0, columnspan=2, sticky="w", padx=5, pady=(3, 5))
        self.method_var.trace_add("write", lambda *a: self._apply_solver_state())
        self.grad_var.trace_add("write", lambda *a: self._apply_solver_state())
        self._apply_solver_state()

    def _apply_solver_state(self):
        """Enables the PCG settings only for the FFT solver and the GRAD settings only if GRAD is on."""
        fft = self.method_var.get() == "FFT"
        for w in (self.pcg_rtol_entry, self.pcg_maxiter_entry):
            w.config(state="normal" if fft else "disabled")
        g = "normal" if self.grad_var.get() else "disabled"
        self.grad_cmin_entry.config(state=g)
        self.grad_clip_check.config(state=g)

if __name__ == "__main__":
    root = tk.Tk()
    app = MainApplication(root)
    app.pack(side="top", fill="both", expand=True)
    root.mainloop()
