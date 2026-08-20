import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from main import run_simulation
from modules.output import _visualize_topology
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import joblib

class MainApplication(tk.Frame):
    def __init__(self, parent, *args, **kwargs):
        tk.Frame.__init__(self, parent, *args, **kwargs)
        self.parent = parent
        parent.title("Fibrillar Adhesive Simulation")

        # Create frames for each section
        self.geometry_frame = ttk.LabelFrame(self, text="Geometry")
        self.geometry_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
        self.create_geometry_widgets()

        self.defect_frame = ttk.LabelFrame(self, text="Defect")
        self.defect_frame.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.create_defect_widgets()

        self.physical_params_frame = ttk.LabelFrame(self, text="Physical Parameters")
        self.physical_params_frame.grid(row=2, column=0, padx=10, pady=10, sticky="ew")
        self.create_physical_params_widgets()

        self.solver_frame = ttk.LabelFrame(self, text="Solver Settings")
        self.solver_frame.grid(row=3, column=0, padx=10, pady=10, sticky="ew")
        self.create_solver_widgets()

        # Run simulation button
        self.run_button = ttk.Button(self, text="Run Simulation", command=self.run_simulation)
        self.run_button.grid(row=4, column=0, padx=10, pady=10)

        # Results tabs
        self.results_notebook = ttk.Notebook(self)
        self.results_notebook.grid(row=0, column=1, rowspan=5, padx=10, pady=10, sticky="nsew")

        self.plot_tab = ttk.Frame(self.results_notebook)
        self.plot2_tab = ttk.Frame(self.results_notebook)
        self.summary_tab = ttk.Frame(self.results_notebook)

        self.results_notebook.add(self.plot2_tab, text="Adhesive topology")
        self.results_notebook.add(self.plot_tab, text="Response curve")
        self.results_notebook.add(self.summary_tab, text="Summary")

        # Text widget for summary
        self.summary_text = tk.Text(self.summary_tab, wrap="word", height=10, width=40)
        self.summary_text.pack(padx=10, pady=10, fill="both", expand=True)

        # Save buttons
        self.save_frame = ttk.Frame(self)
        self.save_frame.grid(row=5, column=1, padx=10, pady=10, sticky="ew")

        self.save_sim_button = ttk.Button(self.save_frame, text="Save Simulation", command=self.save_simulation)
        self.save_sim_button.pack(side="left", padx=5)

        self.save_plot_button = ttk.Button(self.save_frame, text="Save Plot", command=self.save_plot)
        self.save_plot_button.pack(side="left", padx=5)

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

        filepath = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")],
            title="Save Plot"
        )
        if filepath:
            self.fig.savefig(filepath)
            messagebox.showinfo("Save Successful", f"Plot saved to {filepath}")

    def validate_entries(self):
        """Validates all the user inputs."""
        try:
            # Geometry
            n = int(self.n_var.get())
            if n <= 0:
                raise ValueError("n must be positive.")
            float(self.theta_xz_var.get())
            float(self.theta_yz_var.get())

            # Defect validation
            delta = float(self.delta_var.get())
            if delta < 0:
                raise ValueError("delta must be non-negative.")
            float(self.rx_bar_var.get())
            float(self.ry_bar_var.get())

            # Physical parameters
            d_a = float(self.d_a_var.get())
            if d_a < 2:
                raise ValueError("d_a must be >= 2.")
            float(self.nu_var.get())
            fc_val = self.f_c_var.get()
            if fc_val.lower() != "-inf":
                float(fc_val)

            q = float(self.q_var.get())
            if q<=0:
                raise ValueError("Force scale q must be positive.")

            # Solver settings
            beta_target = float(self.beta_target_var.get())
            if beta_target <= 0:
                raise ValueError("beta_target must be positive.")

            # Automatic solver selection
            if n > 50 and self.method_var.get() != "FFT":
                self.method_var.set("FFT")
                # Optionally, disable the dropdown to prevent changes
                # self.solver_frame.children['!combobox'].config(state='disabled')
                tk.messagebox.showinfo("Solver Changed", "For n > 50, the solver has been automatically set to FFT for performance reasons.")


        except ValueError as e:
            tk.messagebox.showerror("Invalid Input", f"Error: {e}\nPlease check your inputs.")
            return False
        return True

    def run_simulation(self):
        if self.validate_entries():
            self.P = {
                'n': int(self.n_var.get()),
                'theta_xz': np.deg2rad(float(self.theta_xz_var.get())),
                'theta_yz': np.deg2rad(float(self.theta_yz_var.get())),
                'fib_distr': self.fib_distr_var.get(),
                'shape': self.shape_var.get(),
                'delta': float(self.delta_var.get()),
                'r_bar': [float(self.rx_bar_var.get()), float(self.ry_bar_var.get())],
                'd_a': float(self.d_a_var.get()),
                'nu': float(self.nu_var.get()),
                'f_c': -np.inf if self.f_c_var.get().lower() == '-inf' else float(self.f_c_var.get()),
                'q': float(self.q_var.get()),
                'RBL': self.rbl_var.get(),
                'GRAD': self.grad_var.get(),
                'method': self.method_var.get(),
                'beta_target': float(self.beta_target_var.get()),
            }
            self.G, self.S = run_simulation(self.P)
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
        self.fig = Figure(figsize=(5, 4), dpi=100)
        ax = self.fig.add_subplot(111)
        ax.plot(self.S['u_history'], self.S['F_history'])
        ax.set_xlabel("Dimensionless Displacement")
        ax.set_ylabel("Dimensionless Force")
        ax.set_title("Force-Displacement Curve")

        canvas = FigureCanvasTkAgg(self.fig, master=self.plot_tab)
        canvas.draw()
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        # Display initial state of adhesive
        self.fig2, ax2 = plt.subplots(1,1,figsize=(5, 4), dpi=100)
        plt.sca(ax2)  # Set current axis to ax for _visualize_topology
        _visualize_topology(self.G)
        ax2.set_title(f"Adhesive Topology\nShape: {self.P['shape']} | Defect: {self.P['delta'] * 100:.1f}%")

        canvas = FigureCanvasTkAgg(self.fig2, master=self.plot2_tab)
        canvas.draw()
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        # Display summary
        summary = (
            f"Maximum Dimensionless Force: {np.max(self.S['F_history']):.4f}\n"
            f"Displacement at Max Force: {self.S['u_history'][np.argmax(self.S['F_history'])]:.4f}"
        )
        self.summary_text.insert(tk.END, summary)

    def create_geometry_widgets(self):
        # Fibrils along diameter (n)
        ttk.Label(self.geometry_frame, text="Fibrils along diameter (n):").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.n_var = tk.StringVar(value="20")
        ttk.Entry(self.geometry_frame, textvariable=self.n_var).grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        # Misalignment angle (theta_xz)
        ttk.Label(self.geometry_frame, text="Misalignment angle xz (°):").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        self.theta_xz_var = tk.StringVar(value="0")
        ttk.Entry(self.geometry_frame, textvariable=self.theta_xz_var).grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        # Misalignment angle (theta_yz)
        ttk.Label(self.geometry_frame, text="Misalignment angle yz (°):").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        self.theta_yz_var = tk.StringVar(value="0")
        ttk.Entry(self.geometry_frame, textvariable=self.theta_yz_var).grid(row=2, column=1, sticky="ew", padx=5, pady=5)

        # Lattice type (fib_distr)
        ttk.Label(self.geometry_frame, text="Lattice type:").grid(row=3, column=0, sticky="w", padx=5, pady=5)
        self.fib_distr_var = tk.StringVar(value="triang")
        ttk.Combobox(self.geometry_frame, textvariable=self.fib_distr_var, values=["triang", "square"]).grid(row=3, column=1, sticky="ew", padx=5, pady=5)

        # Adhesive shape (shape)
        ttk.Label(self.geometry_frame, text="Adhesive shape:").grid(row=4, column=0, sticky="w", padx=5, pady=5)
        self.shape_var = tk.StringVar(value="circ")

        # Bind the combobox to update defect UI state
        shape_combo = ttk.Combobox(self.geometry_frame, textvariable=self.shape_var, values=["circ", "square"])
        shape_combo.grid(row=4, column=1, sticky="ew", padx=5, pady=5)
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

    def _toggle_rbl(self):
        """Disables the beta input when RBL is active and manages mutual exclusivity."""
        if self.rbl_var.get():
            self.beta_target_var.set("1.0")
            self.beta_entry.config(state="disabled")
            if self.grad_var.get():
                self.grad_var.set(False)
        else:
            self.beta_entry.config(state="normal")
            try:
                # Restore default beta if currently set to 1.0
                if abs(float(self.beta_target_var.get()) - 1.0) < 1e-6:
                    self.beta_target_var.set("1.1")
            except ValueError:
                self.beta_target_var.set("1.1")

    def _toggle_grad(self):
        """Manages mutual exclusivity with RBL when Graded Stiffness is checked."""
        if self.grad_var.get() and self.rbl_var.get():
            self.rbl_var.set(False)
            self._toggle_rbl()

    def _on_beta_change(self, event=None):
        """Triggers RBL when user finishes typing and inputs 1 or 1.0."""
        try:
            val = float(self.beta_target_var.get())
            if abs(val - 1.0) < 1e-6 and not self.rbl_var.get():
                self.rbl_var.set(True)
                self._toggle_rbl()
        except ValueError:
            pass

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

        # Poisson's ratio (nu)
        row = row + 1
        ttk.Label(self.physical_params_frame, text="Poisson's ratio (nu):").grid(row=row, column=0, sticky="w", padx=5, pady=5)
        self.nu_var = tk.StringVar(value="0.5")
        ttk.Entry(self.physical_params_frame, textvariable=self.nu_var).grid(row=row, column=1, sticky="ew", padx=5, pady=5)

        # Critical buckling load (f_c)
        row = row + 1
        ttk.Label(self.physical_params_frame, text="Critical buckling load (f꜀):").grid(row=row, column=0, sticky="w", padx=5, pady=5)
        self.f_c_var = tk.StringVar(value="-inf") # 0 for ideally slender fibrils, -inf for ideally short fibrils (no buckling)
        ttk.Entry(self.physical_params_frame, textvariable=self.f_c_var).grid(row=row, column=1, sticky="ew", padx=5, pady=5)

        # Force scale (q=pi*a^2*E/((1-nu^2)*f_max))
        row = row + 1
        ttk.Label(self.physical_params_frame, text="Force scale (q):").grid(row=row, column=0, sticky="w", padx=5, pady=5)
        self.q_var = tk.StringVar(value="1.0")
        ttk.Entry(self.physical_params_frame, textvariable=self.q_var).grid(row=row, column=1, sticky="ew", padx=5, pady=5)

        # Target compliance (beta_target)
        row = row + 1
        ttk.Label(self.physical_params_frame, text="Target compliance (beta):").grid(row=row, column=0, sticky="w",
                                                                                     padx=5, pady=5)
        self.beta_target_var = tk.StringVar(value="1.1")
        self.beta_entry = ttk.Entry(self.physical_params_frame, textvariable=self.beta_target_var)
        self.beta_entry.grid(row=row, column=1, sticky="ew", padx=5, pady=5)

        # Check input when user presses Enter or clicks away
        self.beta_entry.bind("<FocusOut>", self._on_beta_change)
        self.beta_entry.bind("<Return>", self._on_beta_change)

        # Rigid Backing Layer (RBL)
        row = row + 1
        self.rbl_var = tk.BooleanVar()
        ttk.Checkbutton(self.physical_params_frame, text="Rigid Backing Layer (RBL)",
                        variable=self.rbl_var, command=self._toggle_rbl).grid(row=row, column=0, columnspan=2,
                                                                              sticky="w", padx=5, pady=5)
        # Graded stiffness (GRAD)
        row = row + 1
        self.grad_var = tk.BooleanVar()
        ttk.Checkbutton(self.physical_params_frame, text="Graded stiffness (GRAD)",
                        variable=self.grad_var, command=self._toggle_grad).grid(row=row, column=0, columnspan=2,
                                                                                sticky="w", padx=5, pady=5)

    def create_solver_widgets(self):
        row = 0
        # Solver method
        ttk.Label(self.solver_frame, text="Solver method:").grid(row=row, column=0, sticky="w", padx=5, pady=5)
        self.method_var = tk.StringVar(value="FFT")
        ttk.Combobox(self.solver_frame, textvariable=self.method_var, values=["FFT", "Matrix"]).grid(row=row, column=1, sticky="ew", padx=5, pady=5)

if __name__ == "__main__":
    root = tk.Tk()
    app = MainApplication(root)
    app.pack(side="top", fill="both", expand=True)
    root.mainloop()
