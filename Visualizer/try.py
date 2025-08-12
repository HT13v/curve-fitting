import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.optimize import curve_fit
import csv

class CurveFittingVisualizer:
    
    def __init__(self, root):
        self.root = root
        self.root.title("Curve Fitting Visualization Tool")
        self.root.geometry("1200x800")
        
        # Initialize dark mode variable
        self.dark_mode = tk.BooleanVar(value=False)
        
        # Data storage
        self.x_data = np.array([])
        self.y_data = np.array([])
        self.fitted_curves = {}
        
        # Create main frames
        self.control_frame = ttk.LabelFrame(root, text="Controls", padding=10)
        self.visualization_frame = ttk.Frame(root)
        self.education_frame = ttk.LabelFrame(root, text="Educational Content", padding=10)
        
        # Grid layout
        self.control_frame.grid(row=0, column=0, padx=10, pady=5, sticky="nsew")
        self.visualization_frame.grid(row=0, column=1, padx=10, pady=5, sticky="nsew")
        self.education_frame.grid(row=1, column=0, columnspan=2, padx=10, pady=5, sticky="nsew")
        
        # Configure grid weights
        root.grid_rowconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=1)
        
        # Initialize components
        self.setup_control_panel()
        self.setup_visualization()
        self.setup_education_panel()
        
        # Load initial sample data
        self.load_sample_data()
        
        # Apply initial theme
        self.toggle_dark_mode()

    def toggle_dark_mode(self):
        """Toggle between dark and light mode for all widgets"""
        is_dark = self.dark_mode.get()
        
        # Define colors
        bg_color = "#2d2d2d" if is_dark else "#f0f0f0"
        fg_color = "white" if is_dark else "black"
        text_bg = "#3d3d3d" if is_dark else "white"
        highlight_color = "#4a4a4a" if is_dark else "#e0e0e0"
        
        # Update main window
        self.root.configure(bg=bg_color)
        
        # Configure ttk style
        style = ttk.Style()
        style.theme_use('clam')  # 'clam' theme works better with custom colors
        
        # Frame styles
        style.configure('TFrame', background=bg_color)
        style.configure('TLabelframe', background=bg_color, foreground=fg_color)
        style.configure('TLabelframe.Label', background=bg_color, foreground=fg_color)
        
        # Label styles
        style.configure('TLabel', background=bg_color, foreground=fg_color)
        
        # Button styles
        style.configure('TButton', 
                       background=highlight_color, 
                       foreground=fg_color,
                       bordercolor=bg_color)
        style.map('TButton',
                 background=[('active', highlight_color)],
                 foreground=[('active', fg_color)])
        
        # Entry styles
        style.configure('TEntry', 
                       fieldbackground=text_bg,
                       foreground=fg_color,
                       insertcolor=fg_color)
        
        # Notebook styles
        style.configure('TNotebook', background=bg_color)
        style.configure('TNotebook.Tab', 
                        background=highlight_color,
                        foreground=fg_color,
                        padding=[10, 5])
        style.map('TNotebook.Tab',
                 background=[('selected', bg_color)],
                 foreground=[('selected', fg_color)])
        
        # Radio and Check buttons
        style.configure('TRadiobutton', background=bg_color, foreground=fg_color)
        style.configure('TCheckbutton', background=bg_color, foreground=fg_color)
        
        # Scrollbar
        style.configure('Vertical.TScrollbar', 
                       background=highlight_color,
                       troughcolor=bg_color,
                       arrowcolor=fg_color)
        
        # Update all text widgets
        for text_widget in [self.theory_text, self.tutorial_text, self.equation_text]:
            text_widget.configure(
                bg=text_bg,
                fg=fg_color,
                insertbackground=fg_color,
                selectbackground=highlight_color,
                selectforeground=fg_color
            )
        
        # Update the plot
        self.update_plot()

    def setup_control_panel(self):
        """Set up the control panel with all user inputs"""
        # Data input section
        input_frame = ttk.LabelFrame(self.control_frame, text="Data Input", padding=10)
        input_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(input_frame, text="Enter Data Manually", command=self.manual_data_entry).pack(fill=tk.X, pady=2)
        ttk.Button(input_frame, text="Import from CSV", command=self.import_csv).pack(fill=tk.X, pady=2)
        ttk.Button(input_frame, text="Generate Sample Data", command=self.load_sample_data).pack(fill=tk.X, pady=2)
        ttk.Button(input_frame, text="Clear Data", command=self.clear_data).pack(fill=tk.X, pady=2)
        
        # Appearance options
        appearance_frame = ttk.LabelFrame(self.control_frame, text="Appearance", padding=10)
        appearance_frame.pack(fill=tk.X, pady=5)
        
        ttk.Checkbutton(appearance_frame, text="Enable Dark Mode", variable=self.dark_mode, 
                        command=self.toggle_dark_mode).pack(anchor=tk.W)
        
        # Model selection section
        model_frame = ttk.LabelFrame(self.control_frame, text="Fitting Models", padding=10)
        model_frame.pack(fill=tk.X, pady=5)
        
        self.model_var = tk.StringVar(value="Linear")
        models = [
            ("Linear", "linear"),
            ("Quadratic", "quadratic"),
            ("Cubic", "cubic"),
            ("Exponential", "exponential"),
            ("Power Law", "power"),
            ("Logarithmic", "logarithmic")
        ]
        
        for text, mode in models:
            ttk.Radiobutton(model_frame, text=text, variable=self.model_var, value=mode).pack(anchor=tk.W)
        
        # Parameter adjustment
        param_frame = ttk.LabelFrame(self.control_frame, text="Model Parameters", padding=10)
        param_frame.pack(fill=tk.X, pady=5)
        
        self.param_entries = []
        for i in range(3):  # Up to 3 parameters
            frame = ttk.Frame(param_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=f"Param {i+1}:").pack(side=tk.LEFT)
            entry = ttk.Entry(frame, width=10)
            entry.pack(side=tk.RIGHT)
            self.param_entries.append(entry)
        
        ttk.Button(param_frame, text="Auto Fit", command=self.auto_fit).pack(fill=tk.X, pady=5)
        ttk.Button(param_frame, text="Manual Adjust", command=self.manual_adjust).pack(fill=tk.X, pady=2)
        
        # Analysis options
        analysis_frame = ttk.LabelFrame(self.control_frame, text="Analysis Tools", padding=10)
        analysis_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(analysis_frame, text="Show Residuals", command=self.show_residuals).pack(fill=tk.X, pady=2)
        ttk.Button(analysis_frame, text="Compare Models", command=self.compare_models).pack(fill=tk.X, pady=2)
        ttk.Button(analysis_frame, text="Calculate Error Metrics", command=self.show_error_metrics).pack(fill=tk.X, pady=2)
        ttk.Button(analysis_frame, text="Show Calculation Process", command=self.show_calculation_process).pack(fill=tk.X, pady=2)
        
        # Export options
        export_frame = ttk.LabelFrame(self.control_frame, text="Export Results", padding=10)
        export_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(export_frame, text="Save Plot Image", command=self.export_plot).pack(fill=tk.X, pady=2)
        ttk.Button(export_frame, text="Save Equation Data", command=self.export_equation).pack(fill=tk.X, pady=2)

    def setup_visualization(self):
        """Set up the visualization area with matplotlib canvas"""
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.visualization_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Add matplotlib toolbar
        toolbar = NavigationToolbar2Tk(self.canvas, self.visualization_frame)
        toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Add click event for interactive data entry
        self.canvas.mpl_connect('button_press_event', self.on_plot_click)
        
        # Initialize with empty plot
        self.update_plot()

    def setup_education_panel(self):
        """Set up the educational content panel"""
        # Create notebook for different educational tabs
        self.edu_notebook = ttk.Notebook(self.education_frame)
        self.edu_notebook.pack(fill=tk.BOTH, expand=True)
        
        # Theory tab
        theory_frame = ttk.Frame(self.edu_notebook)
        self.theory_text = tk.Text(theory_frame, wrap=tk.WORD, height=10)
        scroll = ttk.Scrollbar(theory_frame, command=self.theory_text.yview)
        self.theory_text.configure(yscrollcommand=scroll.set)
        
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.theory_text.pack(fill=tk.BOTH, expand=True)
        
        # Tutorial tab
        tutorial_frame = ttk.Frame(self.edu_notebook)
        self.tutorial_text = tk.Text(tutorial_frame, wrap=tk.WORD, height=10)
        scroll_tut = ttk.Scrollbar(tutorial_frame, command=self.tutorial_text.yview)
        self.tutorial_text.configure(yscrollcommand=scroll_tut.set)
        
        scroll_tut.pack(side=tk.RIGHT, fill=tk.Y)
        self.tutorial_text.pack(fill=tk.BOTH, expand=True)
        
        # Equations tab
        equation_frame = ttk.Frame(self.edu_notebook)
        self.equation_text = tk.Text(equation_frame, wrap=tk.WORD, height=10)
        scroll_eq = ttk.Scrollbar(equation_frame, command=self.equation_text.yview)
        self.equation_text.configure(yscrollcommand=scroll_eq.set)
        
        scroll_eq.pack(side=tk.RIGHT, fill=tk.Y)
        self.equation_text.pack(fill=tk.BOTH, expand=True)
        
        # Add tabs to notebook
        self.edu_notebook.add(theory_frame, text="Theory")
        self.edu_notebook.add(tutorial_frame, text="Tutorial")
        self.edu_notebook.add(equation_frame, text="Equations")
        
        # Load educational content
        self.load_educational_content()

    def load_educational_content(self):
        """Load educational content into the info panels"""
        # Theory content
        theory_content = """CURVE FITTING THEORY
        
    1. What is Curve Fitting?
    Curve fitting is the process of constructing a curve (mathematical function) that has the best fit to a series of data points.

    2. Purpose:
    - Describe the relationship between variables
    - Predict values between known data points (interpolation)
    - Predict values beyond known data points (extrapolation)

    3. Common Methods:
    - Linear Regression: Fits a straight line (y = ax + b)
    - Polynomial Regression: Fits polynomial functions
    - Nonlinear Regression: Fits exponential, logarithmic, etc.
    """
        self.theory_text.insert(tk.END, theory_content)
        
        # Tutorial content
        tutorial_content = """STEP-BY-STEP TUTORIAL

    1. Getting Started:
    - Enter data manually or import from CSV
    - Click on the plot to add/modify data points

    2. Fitting a Curve:
    - Select a model type from the controls
    - Click 'Auto Fit' to automatically fit the curve
    - Adjust parameters manually if needed

    3. Analyzing Results:
    - View residuals to assess fit quality
    - Compare different models
    - Export results for reports
    """
        self.tutorial_text.insert(tk.END, tutorial_content)
        
        # Equation content
        equation_content = """MODEL EQUATIONS

    1. Linear: y = a*x + b
    - a: slope
    - b: y-intercept

    2. Quadratic: y = a*x² + b*x + c
    - a, b, c: polynomial coefficients

    3. Exponential: y = a*exp(b*x)
    - a: initial value
    - b: growth rate

    4. Power Law: y = a*x^b
    - a: coefficient
    - b: exponent

    5. Logarithmic: y = a*ln(x) + b
    - a: scale factor
    - b: offset
    """
        self.equation_text.insert(tk.END, equation_content)
        
        # Disable editing for all text widgets
        for text_widget in [self.theory_text, self.tutorial_text, self.equation_text]:
            text_widget.config(state=tk.DISABLED)

    def load_sample_data(self):
        """Load sample data for demonstration"""
        self.x_data = np.linspace(0, 10, 20)
        self.y_data = 2.5 * self.x_data**2 - 3.2 * self.x_data + 1.5 + np.random.normal(0, 5, len(self.x_data))
        self.update_plot()

    def clear_data(self):
        """Clear all data points"""
        self.x_data = np.array([])
        self.y_data = np.array([])
        self.fitted_curves = {}
        self.update_plot()

    def manual_data_entry(self):
        """Open dialog for manual data entry"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Enter Data Points")
        
        # Apply dark mode to dialog if needed
        if self.dark_mode.get():
            bg_color = "#2d2d2d"
            fg_color = "white"
            entry_bg = "#3d3d3d"
        else:
            bg_color = "#f0f0f0"
            fg_color = "black"
            entry_bg = "white"
        
        dialog.configure(bg=bg_color)
        
        tk.Label(dialog, text="Enter X and Y values (comma-separated):", 
                bg=bg_color, fg=fg_color).pack(pady=5)
        
        x_frame = tk.Frame(dialog, bg=bg_color)
        tk.Label(x_frame, text="X values:", bg=bg_color, fg=fg_color).pack(side=tk.LEFT)
        x_entry = tk.Entry(x_frame, width=40, bg=entry_bg, fg=fg_color, insertbackground=fg_color)
        x_entry.pack(side=tk.RIGHT)
        x_frame.pack(pady=2)
        
        y_frame = tk.Frame(dialog, bg=bg_color)
        tk.Label(y_frame, text="Y values:", bg=bg_color, fg=fg_color).pack(side=tk.LEFT)
        y_entry = tk.Entry(y_frame, width=40, bg=entry_bg, fg=fg_color, insertbackground=fg_color)
        y_entry.pack(side=tk.RIGHT)
        y_frame.pack(pady=2)
        
        def apply_data():
            try:
                x_str = x_entry.get().strip()
                y_str = y_entry.get().strip()
                
                if x_str and y_str:
                    x = np.array([float(val.strip()) for val in x_str.split(',') if val.strip()])
                    y = np.array([float(val.strip()) for val in y_str.split(',') if val.strip()])
                    
                    if len(x) == len(y):
                        self.x_data = x
                        self.y_data = y
                        self.update_plot()
                        dialog.destroy()
                    else:
                        messagebox.showerror("Error", "X and Y must have the same number of values")
                else:
                    messagebox.showerror("Error", "Please enter values for both X and Y")
            except ValueError:
                messagebox.showerror("Error", "Invalid numeric values entered")
        
        tk.Button(dialog, text="Apply", command=apply_data).pack(pady=10)

    def import_csv(self):
        """Import data from CSV file"""
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if file_path:
            try:
                with open(file_path, 'r') as file:
                    reader = csv.reader(file)
                    data = list(reader)
                    
                    # Try to automatically detect data format
                    if len(data[0]) >= 2:  # Assume first two columns are x and y
                        x = []
                        y = []
                        for row in data:
                            if len(row) >= 2:
                                try:
                                    x.append(float(row[0]))
                                    y.append(float(row[1]))
                                except ValueError:
                                    continue
                        
                        if x and y and len(x) == len(y):
                            self.x_data = np.array(x)
                            self.y_data = np.array(y)
                            self.update_plot()
                        else:
                            messagebox.showerror("Error", "Could not parse valid X,Y pairs from CSV")
                    else:
                        messagebox.showerror("Error", "CSV file must contain at least 2 columns of numeric data")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to read CSV file: {str(e)}")

    def on_plot_click(self, event):
        """Handle mouse clicks on the plot for interactive data entry"""
        if event.inaxes == self.ax:
            x, y = event.xdata, event.ydata
            
            # Check if we're near an existing point to modify it
            modify_index = None
            if len(self.x_data) > 0:
                distances = np.sqrt((self.x_data - x)**2 + (self.y_data - y)**2)
                min_dist = np.min(distances)
                if min_dist < 0.5:  # Threshold for point modification
                    modify_index = np.argmin(distances)
            
            if modify_index is not None:
                # Modify existing point
                self.x_data[modify_index] = x
                self.y_data[modify_index] = y
            else:
                # Add new point
                self.x_data = np.append(self.x_data, x)
                self.y_data = np.append(self.y_data, y)
            
            self.update_plot()

    def auto_fit(self):
        """Automatically fit the selected model to the data"""
        if len(self.x_data) == 0:
            messagebox.showerror("Error", "No data points to fit")
            return
        
        model_type = self.model_var.get()
        
        try:
            if model_type == "linear":
                popt, _ = curve_fit(self.linear_func, self.x_data, self.y_data)
                equation = f"y = {popt[0]:.4f}x + {popt[1]:.4f}"
                y_fit = self.linear_func(self.x_data, *popt)
            
            elif model_type == "quadratic":
                popt, _ = curve_fit(self.quadratic_func, self.x_data, self.y_data)
                equation = f"y = {popt[0]:.4f}x² + {popt[1]:.4f}x + {popt[2]:.4f}"
                y_fit = self.quadratic_func(self.x_data, *popt)
            
            elif model_type == "cubic":
                popt, _ = curve_fit(self.cubic_func, self.x_data, self.y_data)
                equation = f"y = {popt[0]:.4f}x³ + {popt[1]:.4f}x² + {popt[2]:.4f}x + {popt[3]:.4f}"
                y_fit = self.cubic_func(self.x_data, *popt)
            
            elif model_type == "exponential":
                # Initial guess for better convergence
                p0 = [1, 0.1]
                popt, _ = curve_fit(self.exponential_func, self.x_data, self.y_data, p0=p0, maxfev=5000)
                equation = f"y = {popt[0]:.4f}e^({popt[1]:.4f}x)"
                y_fit = self.exponential_func(self.x_data, *popt)
            
            elif model_type == "power":
                popt, _ = curve_fit(self.power_func, self.x_data, self.y_data)
                equation = f"y = {popt[0]:.4f}x^{popt[1]:.4f}"
                y_fit = self.power_func(self.x_data, *popt)
            
            elif model_type == "logarithmic":
                # Filter out x <= 0 for logarithmic
                valid = self.x_data > 0
                if np.sum(valid) < 2:
                    messagebox.showerror("Error", "Logarithmic fit requires positive x values")
                    return
                
                popt, _ = curve_fit(self.logarithmic_func, self.x_data[valid], self.y_data[valid])
                equation = f"y = {popt[0]:.4f}ln(x) + {popt[1]:.4f}"
                y_fit = np.zeros_like(self.x_data)
                y_fit[valid] = self.logarithmic_func(self.x_data[valid], *popt)
            
            self.fitted_curves[model_type] = {
                'equation': equation,
                'y_fit': y_fit,
                'params': popt
            }
            
            self.update_plot()
            
            # Update parameter entries
            for i, param in enumerate(popt):
                if i < len(self.param_entries):
                    self.param_entries[i].delete(0, tk.END)
                    self.param_entries[i].insert(0, f"{param:.4f}")
        
        except Exception as e:
            messagebox.showerror("Fit Error", f"Failed to fit {model_type} model: {str(e)}")

    def manual_adjust(self):
        """Manually adjust the parameters of the current model"""
        model_type = self.model_var.get()
        
        if model_type not in self.fitted_curves:
            messagebox.showerror("Error", "No fitted curve to adjust. Please run Auto Fit first.")
            return
        
        try:
            params = []
            for entry in self.param_entries:
                val = entry.get()
                if val:
                    params.append(float(val))
                else:
                    params.append(0.0)
            
            if model_type == "linear" and len(params) >= 2:
                y_fit = self.linear_func(self.x_data, *params[:2])
                equation = f"y = {params[0]:.4f}x + {params[1]:.4f}"
            
            elif model_type == "quadratic" and len(params) >= 3:
                y_fit = self.quadratic_func(self.x_data, *params[:3])
                equation = f"y = {params[0]:.4f}x² + {params[1]:.4f}x + {params[2]:.4f}"
            
            elif model_type == "cubic" and len(params) >= 4:
                y_fit = self.cubic_func(self.x_data, *params[:4])
                equation = f"y = {params[0]:.4f}x³ + {params[1]:.4f}x² + {params[2]:.4f}x + {params[3]:.4f}"
            
            elif model_type == "exponential" and len(params) >= 2:
                y_fit = self.exponential_func(self.x_data, *params[:2])
                equation = f"y = {params[0]:.4f}e^({params[1]:.4f}x)"
            
            elif model_type == "power" and len(params) >= 2:
                y_fit = self.power_func(self.x_data, *params[:2])
                equation = f"y = {params[0]:.4f}x^{params[1]:.4f}"
            
            elif model_type == "logarithmic" and len(params) >= 2:
                valid = self.x_data > 0
                y_fit = np.zeros_like(self.x_data)
                y_fit[valid] = self.logarithmic_func(self.x_data[valid], *params[:2])
                equation = f"y = {params[0]:.4f}ln(x) + {params[1]:.4f}"
            
            else:
                messagebox.showerror("Error", "Not enough parameters provided for this model")
                return
            
            self.fitted_curves[model_type] = {
                'equation': equation,
                'y_fit': y_fit,
                'params': params
            }
            
            self.update_plot()
        
        except ValueError:
            messagebox.showerror("Error", "Invalid parameter values. Please enter numbers only.")

    def show_residuals(self):
        """Display residuals plot"""
        model_type = self.model_var.get()
        
        if model_type not in self.fitted_curves:
            messagebox.showerror("Error", "No fitted curve to analyze. Please run Auto Fit first.")
            return
        
        residuals = self.y_data - self.fitted_curves[model_type]['y_fit']
        
        # Create a new figure for residuals
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
        
        # Plot data and fit
        ax1.scatter(self.x_data, self.y_data, label='Data')
        ax1.plot(self.x_data, self.fitted_curves[model_type]['y_fit'], 
                'r-', label=f"Fit: {self.fitted_curves[model_type]['equation']}")
        ax1.set_title(f"{model_type.capitalize()} Fit")
        ax1.legend()
        ax1.grid(True)
        
        # Plot residuals
        ax2.scatter(self.x_data, residuals, color='green')
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_title("Residuals Plot")
        ax2.set_xlabel("X")
        ax2.set_ylabel("Residuals")
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()

    def compare_models(self):
        """Compare different fitting models"""
        if len(self.x_data) == 0:
            messagebox.showerror("Error", "No data points to analyze")
            return
        
        models_to_compare = [
            ("Linear", self.linear_func, [0, 0]),
            ("Quadratic", self.quadratic_func, [0, 0, 0]),
            ("Exponential", self.exponential_func, [1, 0.1]),
            ("Power Law", self.power_func, [1, 1])
        ]
        
        results = []
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot original data
        ax.scatter(self.x_data, self.y_data, color='black', label='Data', zorder=5)
        
        # Fit and plot each model
        for name, func, p0 in models_to_compare:
            try:
                popt, _ = curve_fit(func, self.x_data, self.y_data, p0=p0, maxfev=5000)
                y_fit = func(self.x_data, *popt)
                
                # Calculate R-squared
                residuals = self.y_data - y_fit
                ss_res = np.sum(residuals**2)
                ss_tot = np.sum((self.y_data - np.mean(self.y_data))**2)
                r_squared = 1 - (ss_res / ss_tot)
                
                results.append((name, r_squared))
                ax.plot(self.x_data, y_fit, label=f"{name} (R²={r_squared:.3f})")
            
            except:
                continue
        
        ax.set_title("Model Comparison")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend()
        ax.grid(True)
        
        # Create results table
        results.sort(key=lambda x: x[1], reverse=True)  # Sort by R-squared
        
        table_text = "Model Comparison Results:\n\n"
        table_text += "{:<12} {:<10}\n".format("Model", "R-squared")
        table_text += "-"*22 + "\n"
        for name, r2 in results:
            table_text += "{:<12} {:.4f}\n".format(name, r2)
        
        # Show plot and results
        plt.show()
        messagebox.showinfo("Model Comparison", table_text)

    def show_error_metrics(self):
        """Calculate and display error metrics for the current fit"""
        model_type = self.model_var.get()
        
        if model_type not in self.fitted_curves:
            messagebox.showerror("Error", "No fitted curve to analyze. Please run Auto Fit first.")
            return
        
        y_fit = self.fitted_curves[model_type]['y_fit']
        residuals = self.y_data - y_fit
        
        # Calculate metrics
        mse = np.mean(residuals**2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(residuals))
        
        # R-squared
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((self.y_data - np.mean(self.y_data))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # Create report
        report = f"""Error Metrics for {model_type.capitalize()} Fit:
        
Equation: {self.fitted_curves[model_type]['equation']}

Mean Squared Error (MSE): {mse:.4f}
Root Mean Squared Error (RMSE): {rmse:.4f}
Mean Absolute Error (MAE): {mae:.4f}
R-squared: {r_squared:.4f}
"""
        messagebox.showinfo("Error Metrics", report)

    def show_calculation_process(self):
        """Show the calculation process for the current model"""
        model_type = self.model_var.get()
        
        if model_type not in self.fitted_curves:
            messagebox.showerror("Error", "No fitted curve to show process for. Please run Auto Fit first.")
            return
        
        # Create a new window for the calculation process
        process_window = tk.Toplevel(self.root)
        process_window.title(f"{model_type.capitalize()} Fitting Process")
        process_window.geometry("800x600")
        
        # Apply dark mode if needed
        if self.dark_mode.get():
            bg_color = "#2d2d2d"
            fg_color = "white"
            text_bg = "#3d3d3d"
        else:
            bg_color = "#f0f0f0"
            fg_color = "black"
            text_bg = "white"
        
        process_window.configure(bg=bg_color)
        
        # Create a text widget with scrollbar
        text_frame = ttk.Frame(process_window)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        process_text = tk.Text(text_frame, wrap=tk.WORD, bg=text_bg, fg=fg_color, 
                             insertbackground=fg_color, font=('Courier', 10))
        scroll = ttk.Scrollbar(text_frame, command=process_text.yview)
        process_text.configure(yscrollcommand=scroll.set)
        
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        process_text.pack(fill=tk.BOTH, expand=True)
        
        # Get the calculation steps for the current model
        calculation_steps = self.get_calculation_steps(model_type)
        process_text.insert(tk.END, calculation_steps)
        process_text.config(state=tk.DISABLED)
        
        # Add close button
        close_button = ttk.Button(process_window, text="Close", 
                                command=process_window.destroy)
        close_button.pack(pady=10)

    def get_calculation_steps(self, model_type):
        """Return the calculation steps for the specified model type"""
        steps = ""
        
        if model_type == "linear":
            steps = """LINEAR REGRESSION CALCULATION STEPS:

1. The linear model is: y = a*x + b

2. We need to find parameters a (slope) and b (intercept) that minimize the sum of squared residuals.

3. The normal equations are derived from minimizing Σ(y_i - (a*x_i + b))²:

   a = (NΣ(xy) - ΣxΣy) / (NΣ(x²) - (Σx)²)
   b = (Σy - aΣx) / N

4. Where:
   N = number of data points
   Σx = sum of all x values
   Σy = sum of all y values
   Σxy = sum of x*y for all points
   Σx² = sum of x squared for all points

5. For your data:
   N = {n}
   Σx = {sum_x:.4f}
   Σy = {sum_y:.4f}
   Σxy = {sum_xy:.4f}
   Σx² = {sum_x2:.4f}

6. Calculating parameters:
   a = ({n}*{sum_xy:.4f} - {sum_x:.4f}*{sum_y:.4f}) / ({n}*{sum_x2:.4f} - {sum_x:.4f}²)
     = {a_numerator:.4f} / {a_denominator:.4f}
     = {a:.4f}
     
   b = ({sum_y:.4f} - {a:.4f}*{sum_x:.4f}) / {n}
     = {b_numerator:.4f} / {n}
     = {b:.4f}

7. Final equation:
   y = {a:.4f}*x + {b:.4f}
""".format(
    n=len(self.x_data),
    sum_x=np.sum(self.x_data),
    sum_y=np.sum(self.y_data),
    sum_xy=np.sum(self.x_data * self.y_data),
    sum_x2=np.sum(self.x_data**2),
    a_numerator=len(self.x_data)*np.sum(self.x_data * self.y_data) - np.sum(self.x_data)*np.sum(self.y_data),
    a_denominator=len(self.x_data)*np.sum(self.x_data**2) - np.sum(self.x_data)**2,
    a=self.fitted_curves[model_type]['params'][0],
    b_numerator=np.sum(self.y_data) - self.fitted_curves[model_type]['params'][0]*np.sum(self.x_data),
    b=self.fitted_curves[model_type]['params'][1]
)
        
        elif model_type == "quadratic":
            steps = """QUADRATIC REGRESSION CALCULATION STEPS:

1. The quadratic model is: y = a*x² + b*x + c

2. We use least squares method to minimize Σ(y_i - (a*x_i² + b*x_i + c))²

3. This leads to solving the following system of equations:

   aΣx⁴ + bΣx³ + cΣx² = Σx²y
   aΣx³ + bΣx² + cΣx = Σxy
   aΣx² + bΣx + cN = Σy

4. Where:
   N = number of data points
   Σx = sum of all x values
   Σy = sum of all y values
   Σxy = sum of x*y for all points
   Σx² = sum of x squared for all points
   Σx³ = sum of x cubed for all points
   Σx⁴ = sum of x^4 for all points
   Σx²y = sum of x²*y for all points

5. For your data:
   N = {n}
   Σx = {sum_x:.4f}
   Σy = {sum_y:.4f}
   Σxy = {sum_xy:.4f}
   Σx² = {sum_x2:.4f}
   Σx³ = {sum_x3:.4f}
   Σx⁴ = {sum_x4:.4f}
   Σx²y = {sum_x2y:.4f}

6. The system of equations is solved using matrix operations to find a, b, c.

7. Final equation:
   y = {a:.4f}*x² + {b:.4f}*x + {c:.4f}
""".format(
    n=len(self.x_data),
    sum_x=np.sum(self.x_data),
    sum_y=np.sum(self.y_data),
    sum_xy=np.sum(self.x_data * self.y_data),
    sum_x2=np.sum(self.x_data**2),
    sum_x3=np.sum(self.x_data**3),
    sum_x4=np.sum(self.x_data**4),
    sum_x2y=np.sum(self.x_data**2 * self.y_data),
    a=self.fitted_curves[model_type]['params'][0],
    b=self.fitted_curves[model_type]['params'][1],
    c=self.fitted_curves[model_type]['params'][2]
)
        
        elif model_type == "exponential":
            steps = """EXPONENTIAL REGRESSION CALCULATION STEPS:

1. The exponential model is: y = a*e^(b*x)

2. We linearize by taking natural log of both sides:
   ln(y) = ln(a) + b*x

3. Let Y = ln(y), A = ln(a), B = b
   Then the equation becomes linear: Y = A + B*x

4. We perform linear regression on (x, ln(y)) to find A and B.

5. The parameters are calculated as:
   B = (NΣ(x*ln(y)) - ΣxΣln(y)) / (NΣx² - (Σx)²)
   A = (Σln(y) - BΣx) / N

6. Then convert back to original parameters:
   a = e^A
   b = B

7. For your data:
   N = {n}
   Σx = {sum_x:.4f}
   Σln_y = {sum_ln_y:.4f}
   Σx_ln_y = {sum_x_ln_y:.4f}
   Σx² = {sum_x2:.4f}

8. Calculating parameters:
   B = ({n}*{sum_x_ln_y:.4f} - {sum_x:.4f}*{sum_ln_y:.4f}) / ({n}*{sum_x2:.4f} - {sum_x:.4f}²)
     = {B_numerator:.4f} / {B_denominator:.4f}
     = {B:.4f}
     
   A = ({sum_ln_y:.4f} - {B:.4f}*{sum_x:.4f}) / {n}
     = {A_numerator:.4f} / {n}
     = {A:.4f}
     
   a = e^{A:.4f} = {a:.4f}
   b = {B:.4f}

9. Final equation:
   y = {a:.4f}*e^({b:.4f}*x)
""".format(
    n=len(self.x_data),
    sum_x=np.sum(self.x_data),
    sum_ln_y=np.sum(np.log(self.y_data)),
    sum_x_ln_y=np.sum(self.x_data * np.log(self.y_data)),
    sum_x2=np.sum(self.x_data**2),
    B_numerator=len(self.x_data)*np.sum(self.x_data * np.log(self.y_data)) - np.sum(self.x_data)*np.sum(np.log(self.y_data)),
    B_denominator=len(self.x_data)*np.sum(self.x_data**2) - np.sum(self.x_data)**2,
    B=self.fitted_curves[model_type]['params'][1],
    A_numerator=np.sum(np.log(self.y_data)) - self.fitted_curves[model_type]['params'][1]*np.sum(self.x_data),
    A=np.log(self.fitted_curves[model_type]['params'][0]),
    a=self.fitted_curves[model_type]['params'][0],
    b=self.fitted_curves[model_type]['params'][1]
)
        
        elif model_type == "power":
            steps = """POWER LAW REGRESSION CALCULATION STEPS:

1. The power law model is: y = a*x^b

2. We linearize by taking natural log of both sides:
   ln(y) = ln(a) + b*ln(x)

3. Let Y = ln(y), X = ln(x), A = ln(a), B = b
   Then the equation becomes linear: Y = A + B*X

4. We perform linear regression on (ln(x), ln(y)) to find A and B.

5. The parameters are calculated as:
   B = (NΣ(ln(x)*ln(y)) - Σln(x)Σln(y)) / (NΣ(ln(x)²) - (Σln(x))²)
   A = (Σln(y) - BΣln(x)) / N

6. Then convert back to original parameters:
   a = e^A
   b = B

7. For your data (only positive x values used):
   N = {n}
   Σln_x = {sum_ln_x:.4f}
   Σln_y = {sum_ln_y:.4f}
   Σln_x_ln_y = {sum_ln_x_ln_y:.4f}
   Σln_x2 = {sum_ln_x2:.4f}

8. Calculating parameters:
   B = ({n}*{sum_ln_x_ln_y:.4f} - {sum_ln_x:.4f}*{sum_ln_y:.4f}) / ({n}*{sum_ln_x2:.4f} - {sum_ln_x:.4f}²)
     = {B_numerator:.4f} / {B_denominator:.4f}
     = {B:.4f}
     
   A = ({sum_ln_y:.4f} - {B:.4f}*{sum_ln_x:.4f}) / {n}
     = {A_numerator:.4f} / {n}
     = {A:.4f}
     
   a = e^{A:.4f} = {a:.4f}
   b = {B:.4f}

9. Final equation:
   y = {a:.4f}*x^{b:.4f}
""".format(
    n=np.sum(self.x_data > 0),
    sum_ln_x=np.sum(np.log(self.x_data[self.x_data > 0])),
    sum_ln_y=np.sum(np.log(self.y_data[self.x_data > 0])),
    sum_ln_x_ln_y=np.sum(np.log(self.x_data[self.x_data > 0]) * np.log(self.y_data[self.x_data > 0])),
    sum_ln_x2=np.sum(np.log(self.x_data[self.x_data > 0])**2),
    B_numerator=np.sum(self.x_data > 0)*np.sum(np.log(self.x_data[self.x_data > 0]) * np.log(self.y_data[self.x_data > 0])) - np.sum(np.log(self.x_data[self.x_data > 0]))*np.sum(np.log(self.y_data[self.x_data > 0])),
    B_denominator=np.sum(self.x_data > 0)*np.sum(np.log(self.x_data[self.x_data > 0])**2) - np.sum(np.log(self.x_data[self.x_data > 0]))**2,
    B=self.fitted_curves[model_type]['params'][1],
    A_numerator=np.sum(np.log(self.y_data[self.x_data > 0])) - self.fitted_curves[model_type]['params'][1]*np.sum(np.log(self.x_data[self.x_data > 0])),
    A=np.log(self.fitted_curves[model_type]['params'][0]),
    a=self.fitted_curves[model_type]['params'][0],
    b=self.fitted_curves[model_type]['params'][1]
)
        
        elif model_type == "logarithmic":
            steps = """LOGARITHMIC REGRESSION CALCULATION STEPS:

1. The logarithmic model is: y = a*ln(x) + b

2. We perform linear regression on (ln(x), y) to find a and b.

3. The parameters are calculated as:
   a = (NΣ(ln(x)*y) - Σln(x)Σy) / (NΣ(ln(x)²) - (Σln(x))²)
   b = (Σy - aΣln(x)) / N

4. For your data (only positive x values used):
   N = {n}
   Σln_x = {sum_ln_x:.4f}
   Σy = {sum_y:.4f}
   Σln_x_y = {sum_ln_x_y:.4f}
   Σln_x2 = {sum_ln_x2:.4f}

5. Calculating parameters:
   a = ({n}*{sum_ln_x_y:.4f} - {sum_ln_x:.4f}*{sum_y:.4f}) / ({n}*{sum_ln_x2:.4f} - {sum_ln_x:.4f}²)
     = {a_numerator:.4f} / {a_denominator:.4f}
     = {a:.4f}
     
   b = ({sum_y:.4f} - {a:.4f}*{sum_ln_x:.4f}) / {n}
     = {b_numerator:.4f} / {n}
     = {b:.4f}

6. Final equation:
   y = {a:.4f}*ln(x) + {b:.4f}
""".format(
    n=np.sum(self.x_data > 0),
    sum_ln_x=np.sum(np.log(self.x_data[self.x_data > 0])),
    sum_y=np.sum(self.y_data[self.x_data > 0]),
    sum_ln_x_y=np.sum(np.log(self.x_data[self.x_data > 0]) * self.y_data[self.x_data > 0]),
    sum_ln_x2=np.sum(np.log(self.x_data[self.x_data > 0])**2),
    a_numerator=np.sum(self.x_data > 0)*np.sum(np.log(self.x_data[self.x_data > 0]) * self.y_data[self.x_data > 0]) - np.sum(np.log(self.x_data[self.x_data > 0]))*np.sum(self.y_data[self.x_data > 0]),
    a_denominator=np.sum(self.x_data > 0)*np.sum(np.log(self.x_data[self.x_data > 0])**2) - np.sum(np.log(self.x_data[self.x_data > 0]))**2,
    a=self.fitted_curves[model_type]['params'][0],
    b_numerator=np.sum(self.y_data[self.x_data > 0]) - self.fitted_curves[model_type]['params'][0]*np.sum(np.log(self.x_data[self.x_data > 0])),
    b=self.fitted_curves[model_type]['params'][1]
)
        
        elif model_type == "cubic":
            steps = """CUBIC REGRESSION CALCULATION STEPS:

1. The cubic model is: y = a*x³ + b*x² + c*x + d

2. We use least squares method to minimize Σ(y_i - (a*x_i³ + b*x_i² + c*x_i + d))²

3. This leads to solving a system of 4 equations with 4 unknowns (a, b, c, d):

   aΣx⁶ + bΣx⁵ + cΣx⁴ + dΣx³ = Σx³y
   aΣx⁵ + bΣx⁴ + cΣx³ + dΣx² = Σx²y
   aΣx⁴ + bΣx³ + cΣx² + dΣx = Σxy
   aΣx³ + bΣx² + cΣx + dN = Σy

4. The system is solved using matrix operations (typically with LU decomposition or similar method).

5. Final equation:
   y = {a:.4f}*x³ + {b:.4f}*x² + {c:.4f}*x + {d:.4f}
""".format(
    a=self.fitted_curves[model_type]['params'][0],
    b=self.fitted_curves[model_type]['params'][1],
    c=self.fitted_curves[model_type]['params'][2],
    d=self.fitted_curves[model_type]['params'][3]
)
        
        return steps

    def export_plot(self):
        """Export the current plot to an image file"""
        if len(self.x_data) == 0:
            messagebox.showerror("Error", "No data to export")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("PDF Document", "*.pdf")],
            title="Save Plot As")
        
        if file_path:
            try:
                self.fig.savefig(file_path, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Plot saved successfully to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save plot: {str(e)}")

    def export_equation(self):
        """Export the equation and parameters to a text file"""
        model_type = self.model_var.get()
        
        if model_type not in self.fitted_curves:
            messagebox.showerror("Error", "No fitted curve to export. Please run Auto Fit first.")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text File", "*.txt"), ("CSV File", "*.csv")],
            title="Save Equation As")
        
        if file_path:
            try:
                with open(file_path, 'w') as f:
                    f.write(f"Curve Fitting Results\n\n")
                    f.write(f"Model Type: {model_type.capitalize()}\n")
                    f.write(f"Equation: {self.fitted_curves[model_type]['equation']}\n\n")
                    
                    if file_path.endswith('.csv'):
                        # Write CSV format
                        f.write("Parameter,Value\n")
                        for i, param in enumerate(self.fitted_curves[model_type]['params']):
                            f.write(f"Param {i+1},{param:.6f}\n")
                    else:
                        # Write text format
                        f.write("Parameters:\n")
                        for i, param in enumerate(self.fitted_curves[model_type]['params']):
                            f.write(f"  Param {i+1}: {param:.6f}\n")
                
                messagebox.showinfo("Success", f"Equation data saved successfully to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save equation data: {str(e)}")

    def update_plot(self):
        """Update the plot with current data and fits"""
        self.ax.clear()

        # Check if dark mode is enabled
        is_dark = self.dark_mode.get()

        # Set colors based on mode
        bg_color = "#2d2d2d" if is_dark else "white"
        label_color = "white" if is_dark else "black"
        grid_color = "#4a4a4a" if is_dark else "#e0e0e0"
        data_color = "#1f77b4"  # Blue for data points
        fit_color = "#ff7f0e"   # Orange for fitted curves

        # Set background color
        self.ax.set_facecolor(bg_color)
        self.fig.patch.set_facecolor(bg_color)

        # Plot data points if they exist
        if len(self.x_data) > 0:
            self.ax.scatter(self.x_data, self.y_data, label='Data Points', color=data_color, zorder=5)

        # Plot fitted curves
        for model_type, fit_data in self.fitted_curves.items():
            if len(self.x_data) == len(fit_data['y_fit']):
                self.ax.plot(self.x_data, fit_data['y_fit'],
                            label=f"{model_type.capitalize()}: {fit_data['equation']}",
                            color=fit_color,
                            linewidth=2)

        # Set labels and titles
        self.ax.set_title("Curve Fitting Visualization", color=label_color)
        self.ax.set_xlabel("X", color=label_color)
        self.ax.set_ylabel("Y", color=label_color)

        # Update tick parameters
        self.ax.tick_params(axis='both', colors=label_color)

        # Enable grid and legend
        if len(self.x_data) > 0 or self.fitted_curves:
            self.ax.grid(True, color=grid_color)
            legend = self.ax.legend(facecolor=bg_color, edgecolor=label_color)
            for text in legend.get_texts():
                text.set_color(label_color)

        # Redraw canvas
        self.canvas.draw()

    # Mathematical model functions
    @staticmethod
    def linear_func(x, a, b):
        return a * x + b
    
    @staticmethod
    def quadratic_func(x, a, b, c):
        return a * x**2 + b * x + c
    
    @staticmethod
    def cubic_func(x, a, b, c, d):
        return a * x**3 + b * x**2 + c * x + d
    
    @staticmethod
    def exponential_func(x, a, b):
        return a * np.exp(b * x)
    
    @staticmethod
    def power_func(x, a, b):
        return a * np.power(x, b)
    
    @staticmethod
    def logarithmic_func(x, a, b):
        return a * np.log(x) + b

# Run the application
if __name__ == "__main__":
    root = tk.Tk()
    app = CurveFittingVisualizer(root)
    root.mainloop()