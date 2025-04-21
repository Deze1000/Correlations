import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy import signal
import psutil

class Tooltip:
    """Custom tooltip for displaying hover text on widgets."""
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        widget.bind("<Enter>", self.show_tip)
        widget.bind("<Leave>", self.hide_tip)

    def show_tip(self, event=None):
        if self.tip_window or not self.text:
            return
        x, y, _, _ = self.widget.bbox("insert")
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 25
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(tw, text=self.text, background="yellow", relief="solid", borderwidth=1)
        label.pack()

    def hide_tip(self, event=None):
        if self.tip_window:
            self.tip_window.destroy()
            self.tip_window = None

class ChabocheGUI:
    """GUI application for calibrating Chaboche parameters and generating hysteresis loops."""
    
    def __init__(self, root):
        self.root = root
        root.title("Chaboche Parameter GUI")
        root.geometry("1200x900")

        self.imported_strain_profile = None
        self.step_controls = {}
        self.max_strain_limit = 0.15  # Set to accept ±0.14 strains

        s = ttk.Style()
        s.configure('TLabel', font=('Arial', 11))
        s.configure('TEntry', font=('Arial', 11))
        s.configure('TButton', font=('Arial', 11, 'bold'))

        tab_control = ttk.Notebook(root)
        self.input_tab = ttk.Frame(tab_control)
        self.output_tab = ttk.Frame(tab_control)

        tab_control.add(self.input_tab, text='Input Parameters')
        tab_control.add(self.output_tab, text='Output Parameters')
        tab_control.pack(expand=1, fill='both')

        self.create_input_tab()
        self.create_output_tab()

    def create_input_tab(self):
        """Create the input tab for material properties and Chaboche parameters."""
        input_frame = ttk.LabelFrame(self.input_tab, text="Input Material Properties")
        input_frame.pack(padx=10, pady=10, fill='x')

        self.entries = {}
        inputs = ["E (GPa)", "YS (MPa)", "UTS (MPa)", "εᵨ (%)"]
        for i, label in enumerate(inputs):
            ttk.Label(input_frame, text=label).grid(row=i//4, column=(i%4)*2, padx=5, pady=5, sticky='w')
            entry = ttk.Entry(input_frame)
            entry.grid(row=i//4, column=(i%4)*2+1, padx=5, pady=5, sticky='ew')
            self.entries[label] = entry

        iso_frame = ttk.LabelFrame(self.input_tab, text="Isotropic Hardening Outputs (in MPa)")
        iso_frame.pack(padx=10, pady=10, fill='x')

        iso_labels = ["σ|₀ (MPa)", "Q (MPa)", "b"]
        self.iso_outputs = {}
        for i, label in enumerate(iso_labels):
            ttk.Label(iso_frame, text=label).grid(row=0, column=i*2, padx=5, pady=5, sticky='w')
            entry = ttk.Entry(iso_frame)
            entry.grid(row=0, column=i*2+1, padx=5, pady=5, sticky='ew')
            self.iso_outputs[label] = entry

        kin_frame = ttk.LabelFrame(self.input_tab, text="Kinematic Hardening Outputs (C's in MPa)")
        kin_frame.pack(padx=10, pady=10, fill='x')

        kin_labels = ["C1 (MPa)", "C2 (MPa)", "C3 (MPa)", "γ1", "γ2", "γ3"]
        self.kin_outputs = {}
        for i, label in enumerate(kin_labels):
            ttk.Label(kin_frame, text=label).grid(row=0, column=i*2, padx=5, pady=5, sticky='w')
            entry = ttk.Entry(kin_frame)
            entry.grid(row=0, column=i*2+1, padx=5, pady=5, sticky='ew')
            self.kin_outputs[label] = entry

        ttk.Button(self.input_tab, text="Calibrate Chaboche Parameters", command=self.calibrate_parameters).pack(pady=5)

    def create_output_tab(self):
        """Create the output tab for load settings and hysteresis loop generation."""
        load_frame = ttk.LabelFrame(self.output_tab, text="Load Settings")
        load_frame.pack(padx=10, pady=10, fill='x')
        self.load_settings = {}

        load_inputs = [("Amplitude (%)", "1"), ("Cycles", "2")]
        for i, (label, default) in enumerate(load_inputs):
            ttk.Label(load_frame, text=label).grid(row=0, column=i*2, padx=5, pady=5, sticky='w')
            entry = ttk.Entry(load_frame)
            entry.insert(0, default)
            entry.grid(row=0, column=i*2+1, padx=5, pady=5, sticky='ew')
            self.load_settings[label] = entry

        step_frame = ttk.LabelFrame(self.output_tab, text="Step Controls")
        step_frame.pack(padx=10, pady=10, fill='x')

        step_inputs = [("Initial Increment", "0.01", "Initial time step for simulation"),
                       ("Total Time", "1.0", "Total simulation time"),
                       ("Min Increment", "1e-5", "Minimum allowable time step"),
                       ("Max Increment", "1.0", "Maximum allowable time step")]
        for i, (label, default, tooltip) in enumerate(step_inputs):
            lbl = ttk.Label(step_frame, text=label)
            lbl.grid(row=0, column=i*2, padx=5, pady=5, sticky='w')
            Tooltip(lbl, tooltip)
            entry = ttk.Entry(step_frame)
            entry.insert(0, default)
            entry.grid(row=0, column=i*2+1, padx=5, pady=5, sticky='ew')
            self.step_controls[label] = entry

        button_frame = ttk.Frame(self.output_tab)
        button_frame.pack(pady=10)
        self.header_var = tk.BooleanVar(value=True)  # Default to True for header
        ttk.Checkbutton(button_frame, text="CSV Has Header", variable=self.header_var).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Import Load Profile", command=self.import_load_profile).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Generate Hysteresis Loops", command=self.generate_hysteresis_loops).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Clear All", command=self.clear_all).pack(side='left', padx=5)

        self.output_text = tk.Text(self.output_tab, height=10, font=('Courier', 10))
        self.output_text.pack(padx=10, pady=10, fill='x')

        self.figure = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.output_tab)
        self.canvas.get_tk_widget().pack(padx=10, pady=10, fill='both', expand=True)

        log_frame = ttk.LabelFrame(self.output_tab, text="Log Console")
        log_frame.pack(padx=10, pady=10, fill='both', expand=True)
        self.log_console = tk.Text(log_frame, height=8, font=('Courier', 9), bg='black', fg='lime')
        self.log_console.pack(padx=5, pady=5, fill='both', expand=True)

        self.progress = ttk.Progressbar(self.output_tab, mode='determinate', maximum=100)
        self.progress.pack(padx=10, pady=5, fill='x')

    def validate_numeric(self, entries, allow_negative=None):
        """Validate that entry fields contain valid numeric values.

        Args:
            entries (dict): Dictionary of label-entry pairs.
            allow_negative (list): List of labels allowing negative values.
        """
        allow_negative = allow_negative or []
        for label, entry in entries.items():
            value = entry.get().strip()
            if not value:
                raise ValueError(f"Empty input for {label}")
            try:
                float(value)
            except ValueError:
                raise ValueError(f"Invalid numeric input for {label}")
            if float(value) < 0 and label not in allow_negative:
                raise ValueError(f"Negative value not allowed for {label}")
            if label == "E (GPa)" and float(value) > 1000:
                if not messagebox.askyesno("Warning", f"Young's modulus ({value} GPa) is unusually high. Proceed?"):
                    raise ValueError(f"Young's modulus too high")

    def log_message(self, message):
        """Log a message to the console and auto-scroll."""
        self.log_console.insert(tk.END, f"{message}\n")
        self.log_console.see(tk.END)

    def clear_all(self):
        """Clear all fields, plot, and log console."""
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        for entry in self.iso_outputs.values():
            entry.delete(0, tk.END)
        for entry in self.kin_outputs.values():
            entry.delete(0, tk.END)
        for entry in self.load_settings.values():
            entry.delete(0, tk.END)
        self.load_settings["Amplitude (%)"].insert(0, "1")
        self.load_settings["Cycles"].insert(0, "2")
        for label, entry in self.step_controls.items():
            defaults = {"Initial Increment": "0.01", "Total Time": "1.0", 
                       "Min Increment": "1e-5", "Max Increment": "1.0"}
            entry.delete(0, tk.END)
            entry.insert(0, defaults[label])
        self.output_text.delete(1.0, tk.END)
        self.figure.clf()
        self.ax = self.figure.add_subplot(111)
        self.canvas.draw()
        self.log_console.delete(1.0, tk.END)
        self.imported_strain_profile = None
        self.header_var.set(True)
        self.log_message("All fields, plot, and console cleared.")

    def calibrate_parameters(self):
        """Calibrate Chaboche parameters based on material properties."""
        try:
            self.log_message("Calibrating Chaboche parameters...")
            self.validate_numeric(self.entries, allow_negative=[])

            E = float(self.entries["E (GPa)"].get()) * 1000
            YS = float(self.entries["YS (MPa)"].get())
            UTS = float(self.entries["UTS (MPa)"].get())
            eps_u = float(self.entries["εᵨ (%)"].get()) / 100

            sigma_0 = 0.88 * YS + 9
            Q = UTS - YS
            b = -math.log(0.005) / (eps_u - sigma_0 / E)

            # Adjusted for stresses ~400 MPa
            C1 = 5.0 * YS + 2000
            C2 = 2.5 * YS + 500
            C3 = 1.0 * YS + 100

            gamma1 = C1 / (0.003 * YS ** 2 - 1.78 * YS + 376.17) / 2
            gamma2 = C2 / (0.0015 * YS ** 2 - 0.89 * YS + 188.08) / 2
            gamma3 = C3 / (0.001 * YS ** 2 - 0.53 * YS + 112.06) / 2

            self.iso_outputs["σ|₀ (MPa)"].delete(0, tk.END)
            self.iso_outputs["σ|₀ (MPa)"].insert(0, f"{sigma_0:.2f}")
            self.iso_outputs["Q (MPa)"].delete(0, tk.END)
            self.iso_outputs["Q (MPa)"].insert(0, f"{Q:.2f}")
            self.iso_outputs["b"].delete(0, tk.END)
            self.iso_outputs["b"].insert(0, f"{b:.4f}")

            self.kin_outputs["C1 (MPa)"].delete(0, tk.END)
            self.kin_outputs["C1 (MPa)"].insert(0, f"{C1:.2f}")
            self.kin_outputs["C2 (MPa)"].delete(0, tk.END)
            self.kin_outputs["C2 (MPa)"].insert(0, f"{C2:.2f}")
            self.kin_outputs["C3 (MPa)"].delete(0, tk.END)
            self.kin_outputs["C3 (MPa)"].insert(0, f"{C3:.2f}")
            self.kin_outputs["γ1"].delete(0, tk.END)
            self.kin_outputs["γ1"].insert(0, f"{gamma1:.2f}")
            self.kin_outputs["γ2"].delete(0, tk.END)
            self.kin_outputs["γ2"].insert(0, f"{gamma2:.2f}")
            self.kin_outputs["γ3"].delete(0, tk.END)
            self.kin_outputs["γ3"].insert(0, f"{gamma3:.2f}")

            self.log_message("Calibration complete.")
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            self.log_message(f"Error: {str(e)}")
        except Exception as e:
            messagebox.showerror("Calibration Error", f"Unexpected error: {str(e)}")
            self.log_message(f"Unexpected Error: {str(e)}")

    def import_load_profile(self):
        """Import a strain profile from a file."""
        try:
            filepath = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All files", "*.*")])
            if not filepath:
                self.log_message("No file selected.")
                return

            if os.path.getsize(filepath) == 0:
                raise ValueError("Selected file is empty.")

            ext = os.path.splitext(filepath)[1].lower()
            if ext not in ['.csv', '.txt', '.xlsx']:
                raise ValueError("File must be CSV (.csv, .txt) or Excel (.xlsx)")

            # Auto-detect header
            with open(filepath, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                is_header = not all(x.replace('.', '', 1).replace('-', '', 1).isdigit() for x in first_line.split(','))

            header = 0 if is_header else None
            skiprows = 0  # Preserve all data rows

            if ext == '.xlsx':
                df = pd.read_excel(filepath, header=header, skiprows=skiprows)
            else:
                try:
                    df = pd.read_csv(filepath, header=header, skiprows=skiprows, encoding='utf-8', sep=r'\s*,\s*|\s+', engine='python')
                except UnicodeDecodeError:
                    df = pd.read_csv(filepath, header=header, skiprows=skiprows, encoding='latin1', sep=r'\s*,\s*|\s+', engine='python')

            if df.empty:
                raise ValueError("Imported file contains no data.")
            if df.shape[1] != 2:
                raise ValueError(f"File must have 2 columns: time, strain (found {df.shape[1]} columns).")
            if not df.apply(lambda x: pd.to_numeric(x, errors='coerce').notnull().all()).all():
                raise ValueError("File contains non-numeric data.")

            self.log_message(f"Imported file: {os.path.basename(filepath)}, {df.shape[0]} rows, {df.shape[1]} columns.")

            # Validate strain range
            strains = df.iloc[:, 1].values
            max_strain = np.max(np.abs(strains))
            preview = df.head().to_string(index=False)
            dialog_message = (
                f"File: {os.path.basename(filepath)}\n"
                f"Rows: {df.shape[0]}\n"
                f"Max strain: {max_strain:.3f} (limit: {self.max_strain_limit})\n\n"
                f"First 5 rows:\n{preview}\n\n"
                f"Proceed with import?"
            )
            if max_strain > self.max_strain_limit:
                dialog_message += "\nNote: Max strain exceeds limit. Continue anyway?"
            proceed = messagebox.askyesno("Confirm Import", dialog_message)
            self.log_message(f"Import confirmation: Max strain = {max_strain:.3f}, User chose: {'Yes' if proceed else 'No'}")
            if not proceed:
                raise ValueError("Import aborted by user.")

            self.imported_strain_profile = df.values.tolist()
            self.log_message(f"Successfully imported {len(df)} strain points: {strains.tolist()}")

        except ValueError as e:
            messagebox.showerror("Load Profile Error", str(e))
            self.log_message(f"Load Profile Error: {str(e)}")
        except Exception as e:
            messagebox.showerror("Load Profile Error", f"Failed to read file: {str(e)}")
            self.log_message(f"Load Profile Error: {str(e)}")

    def plot_strain_profile(self):
        """Plot the imported strain profile."""
        try:
            if not self.imported_strain_profile:
                raise ValueError("No strain profile imported")
            times, strains = zip(*self.imported_strain_profile)
            self.figure.clf()
            self.ax = self.figure.add_subplot(111)
            self.ax.plot(times, strains, label="Strain Profile", color="blue", linestyle="-")
            self.ax.set_xlabel("Time")
            self.ax.set_ylabel("Strain")
            self.ax.set_title("Imported Strain Profile")
            self.ax.grid(True)
            self.ax.legend()
            self.canvas.draw()
            self.log_message("Strain profile plotted.")
        except Exception as e:
            messagebox.showerror("Plot Error", str(e))
            self.log_message(f"Plot Error: {str(e)}")

    def generate_waveform(self, t, amp, cycles):
        """Generate a sinusoidal waveform.

        Args:
            t (np.ndarray): Time array.
            amp (float): Amplitude.
            cycles (int): Number of cycles.

        Returns:
            np.ndarray: Sinusoidal waveform.
        """
        t_scaled = t * cycles
        return amp * np.sin(2 * np.pi * t_scaled)

    def generate_hysteresis_loops(self):
        """Generate and plot cyclic hysteresis loops using the Chaboche model."""
        try:
            self.log_message("Generating hysteresis loops...")
            self.progress['value'] = 0
            self.progress.update()

            self.validate_numeric(self.entries, allow_negative=[])
            self.validate_numeric(self.load_settings, allow_negative=[])
            self.validate_numeric(self.step_controls, allow_negative=[])
            self.validate_numeric(self.iso_outputs, allow_negative=["Q (MPa)"])
            self.validate_numeric(self.kin_outputs, allow_negative=[])

            E = float(self.entries["E (GPa)"].get()) * 1e3
            amp = float(self.load_settings["Amplitude (%)"].get()) / 100
            cycles = int(self.load_settings["Cycles"].get())
            sigma_0 = float(self.iso_outputs["σ|₀ (MPa)"].get())
            Q = float(self.iso_outputs["Q (MPa)"].get())
            b = float(self.iso_outputs["b"].get())
            C = [float(self.kin_outputs[f"C{i} (MPa)"].get()) for i in range(1, 4)]
            gamma = [float(self.kin_outputs[f"γ{i}"].get()) for i in range(1, 4)]
            init_inc = float(self.step_controls["Initial Increment"].get())
            total_time = float(self.step_controls["Total Time"].get())
            min_inc = float(self.step_controls["Min Increment"].get())
            max_inc = float(self.step_controls["Max Increment"].get())

            data_size = len(self.imported_strain_profile) if self.imported_strain_profile else 200 * cycles
            if data_size > 10000:
                memory = psutil.virtual_memory()
                if memory.percent > 80:
                    if not messagebox.askyesno("Warning", "Large dataset detected and memory usage is high. Proceed?"):
                        raise ValueError("Aborted due to high memory usage")

            strain_steps = []
            if self.imported_strain_profile:
                strain_steps = self.imported_strain_profile
                strains = [s[1] for s in strain_steps]
                self.log_message("Using imported strain profile.")
                self.log_message(f"First 10 strains: {strains[:10]}")
            else:
                t_steps = int(total_time / init_inc)
                t = np.linspace(0, total_time, t_steps + 1)
                strains = self.generate_waveform(t, amp, cycles)
                strain_steps = [(t[i], strains[i]) for i in range(len(t))]
                self.log_message("Using sinusoidal waveform.")
                self.log_message(f"First 10 strains: {strains[:10].tolist()}")

            times, strains = zip(*strain_steps)
            stresses, plastic_strains = self.simulate_chaboche(E, sigma_0, Q, b, C, gamma, strains, init_inc, min_inc, max_inc)

            if np.any(np.abs(stresses) > 1e4):
                self.log_message(f"Warning: Stresses exceed 10,000 MPa (max = {np.max(np.abs(stresses)):.2f} MPa)")
                if not messagebox.askyesno("Warning", f"Computed stresses exceed 10,000 MPa (max = {np.max(np.abs(stresses)):.2f} MPa). Proceed?"):
                    raise ValueError("Stresses too high")

            self.output_text.delete(1.0, tk.END)
            self.output_text.insert(tk.END, "Time,Strain,Stress (MPa),Plastic Strain\n")
            for t, eps, sig, eps_p in zip(times, strains, stresses, plastic_strains):
                self.output_text.insert(tk.END, f"{t:.6f},{eps:.6f},{sig:.2f},{eps_p:.6f}\n")

            self.figure.clf()
            self.ax = self.figure.add_subplot(111)
            self.ax.plot(strains, stresses, label="Hysteresis Loops", color="blue", linestyle="-")
            self.ax.set_xlabel("Strain")
            self.ax.set_ylabel("Stress (MPa)")
            self.ax.set_title("Cyclic Hysteresis Loops")
            self.ax.grid(True)
            self.ax.legend()
            self.canvas.draw()

            self.log_message("Hysteresis loops generated and plotted.")
            self.progress['value'] = 100
            self.progress.update()

            save_plot = messagebox.askyesno("Save Plot", "Save plot as PNG?")
            if save_plot:
                plot_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png")])
                if plot_path:
                    self.figure.savefig(plot_path)
                    self.log_message(f"Plot saved: {plot_path}")

            save_excel = messagebox.askyesno("Export to Excel", "Export results to Excel?")
            if save_excel:
                filepath = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files", "*.xlsx")])
                if filepath:
                    df = pd.DataFrame({
                        "Time": times,
                        "Strain": strains,
                        "Stress (MPa)": stresses,
                        "Plastic Strain": plastic_strains
                    })
                    df.to_excel(filepath, index=False)
                    self.log_message(f"Excel file saved: {filepath}")

        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            self.log_message(f"Error: {str(e)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate hysteresis loops: {str(e)}")
            self.log_message(f"Error: {str(e)}")
        finally:
            self.progress['value'] = 0
            self.progress.update()

    def bisection_solver(self, f, E, C, gamma, tol=1e-8, max_iter=50):
        """Fallback bisection solver for plastic strain increment.

        Args:
            f (float): Yield function value.
            E (float): Young's modulus (MPa).
            C (list): Kinematic hardening moduli (MPa).
            gamma (list): Kinematic hardening parameters.
            tol (float): Convergence tolerance.
            max_iter (int): Maximum iterations.

        Returns:
            float: Plastic strain increment.
        """
        a, b = 0.0, 1e-3
        for _ in range(max_iter):
            delta_eps_p = (a + b) / 2
            denom = E + sum(C[i] * gamma[i] / (1.0 + gamma[i] * delta_eps_p) for i in range(3))
            residual = f - denom * delta_eps_p
            self.log_message(f"Bisection: residual = {residual:.2e}, delta_eps_p = {delta_eps_p:.2e}")
            if abs(residual) < tol or (b - a) / 2 < tol:
                return max(0.0, min(delta_eps_p, 1e-3))
            if residual > 0:
                a = delta_eps_p
            else:
                b = delta_eps_p
        self.log_message("Bisection solver: Max iterations reached.")
        return max(0.0, min(delta_eps_p, 1e-3))

    def solve_plastic_increment(self, f, E, C, gamma, tol=1e-8, max_iter=50):
        """Solve for plastic strain increment using Newton-Raphson with adaptive sizing.

        Args:
            f (float): Yield function value.
            E (float): Young's modulus (MPa).
            C (list): Kinematic hardening moduli (MPa).
            gamma (list): Kinematic hardening parameters.
            tol (float): Convergence tolerance.
            max_iter (int): Maximum iterations.

        Returns:
            float: Plastic strain increment.
        """
        delta_eps_p = f / (E + sum(C[i] * gamma[i] for i in range(3)))  # Initial guess
        max_step = 1e-1  # Increased for varying plastic strain
        for _ in range(max_iter):
            denom = E + sum(C[i] * gamma[i] / (1.0 + gamma[i] * delta_eps_p) for i in range(3))
            residual = f - denom * delta_eps_p
            deriv = -(E + sum(C[i] * gamma[i] / (1.0 + gamma[i] * delta_eps_p)**2 for i in range(3)))
            self.log_message(f"Newton: residual = {residual:.2e}, delta_eps_p = {delta_eps_p:.2e}, deriv = {deriv:.2e}")
            if abs(deriv) < 1e-10:
                self.log_message("Newton-Raphson: Near-zero derivative, switching to bisection.")
                return self.bisection_solver(f, E, C, gamma, tol, max_iter)
            delta = residual / deriv
            if abs(delta) > max_step:
                delta = max_step * np.sign(delta)
            delta_eps_p -= delta
            if delta_eps_p < 0:
                delta_eps_p = 0.0
            if abs(delta) < tol or abs(residual) < tol:
                break
        if _ == max_iter - 1:
            self.log_message("Newton-Raphson: Max iterations reached, switching to bisection.")
            return self.bisection_solver(f, E, C, gamma, tol, max_iter)
        return max(0.0, min(delta_eps_p, max_step))

    def simulate_chaboche(self, E, sigma_0, Q, b, C, gamma, strains, init_inc, min_inc, max_inc):
        """Simulate the Chaboche model with vectorized computations and step control.

        Args:
            E (float): Young's modulus (MPa).
            sigma_0 (float): Initial yield stress (MPa).
            Q (float): Isotropic hardening parameter (MPa).
            b (float): Isotropic hardening rate.
            C (list): Kinematic hardening moduli (MPa).
            gamma (list): Kinematic hardening parameters.
            strains (list): Input strain profile.
            init_inc (float): Initial time increment.
            min_inc (float): Minimum time increment.
            max_inc (float): Maximum time increment.

        Returns:
            tuple: Stresses and plastic strains.
        """
        strains = np.array(strains)
        n_steps = len(strains)
        stresses = np.zeros(n_steps)
        plastic_strains = np.zeros(n_steps)
        eps_p = 0.0
        R = 0.0
        alpha = np.zeros(3)
        sigma = 0.0

        current_inc = init_inc
        i = 0
        while i < n_steps:
            trial_indices = np.arange(i, min(i + 100, n_steps))
            eps_chunk = strains[trial_indices]
            sigma_trial = E * (eps_chunk - eps_p)
            alpha_total = np.sum(alpha)
            yield_stress = sigma_0 + R
            f = np.abs(sigma_trial - alpha_total) - yield_stress

            for j, idx in enumerate(trial_indices):
                if f[j] <= 1e-6:  # Elastic step
                    sigma = sigma_trial[j]
                    delta_eps_p = 0.0
                else:
                    delta_eps_p = self.solve_plastic_increment(f[j], E, C, gamma)
                    sign = np.sign(sigma_trial[j] - alpha_total)
                    self.log_message(f"Step {idx}: f = {f[j]:.2e}, sign = {sign}, delta_eps_p = {delta_eps_p:.2e}")
                    eps_p += delta_eps_p * sign
                    R += b * (Q - R) * delta_eps_p
                    for k in range(3):
                        alpha[k] += C[k] * delta_eps_p * sign - gamma[k] * alpha[k] * delta_eps_p
                    sigma = E * (eps_chunk[j] - eps_p)

                    if delta_eps_p > max_inc:
                        current_inc = max(min_inc, current_inc / 2)
                        self.log_message(f"Reducing increment to {current_inc} at step {idx}")
                        break
                    elif delta_eps_p < min_inc * 10:
                        current_inc = min(max_inc, current_inc * 2)

                stresses[idx] = sigma
                plastic_strains[idx] = eps_p

            i += len(trial_indices)
            self.progress['value'] = (i / n_steps) * 100
            self.progress.update()

        return stresses, plastic_strains

if __name__ == '__main__':
    root = tk.Tk()
    app = ChabocheGUI(root)
    root.mainloop()