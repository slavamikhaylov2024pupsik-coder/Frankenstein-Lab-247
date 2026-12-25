from __future__ import print_function
import numpy as np
from scipy.integrate import solve_ivp

# Parameters for Bio-Electrohydrogel Soil Shunt
D_water = 1.5e-9       # Diffusion coefficient [m²/s]
epsilon = 0.4          # Soil porosity
C0 = 0.01            # Initial ion concentration [mol/m³]
sigma = 0.02         # Gel conductivity [S/m]
V_app = 1.5          # Applied voltage [V]
L = 0.2              # Depth of insertion [m]
t_final = 48*3600    # 48 hours [s]

def electro migration(t, C):
    """1D Nernst-Planck simplification: ∂C/∂t = D ∂²C/∂x² - (zF/RT)D ∂/∂x(C ∂φ/∂x)"""
    # Assuming uniform electric field E = V/L and unit charge z=1
    E = V_app / L
    # Source term due to electromigration
    source = - (1.0 * 96485 / (8.314 * 298)) * D_water * E * np.gradient(C)
    # Diffusion term
    D2C = np.gradient(np.gradient(C))  # simplified Laplacian
    return D2C + source

# Initial condition: uniform concentration
x = np.linspace(0, L, 100)
C_init = np.full_like(x, C0)

# Solve over time
sol = solve_ivp(electro migration, [0, t_final], C_init, t_eval=np.linspace(0, t_final, 10),
                method='RK45')

# Performance metrics
avg_conc_final = np.mean(sol.y[:,-1])
flux_integral = np.trapz(sol.y[:,-1], x)

print("=== Bio-Electrohydrogel Soil Shunt Simulation ===")
print("Applied Voltage: {:.2f} V".format(V_app))
print("Insertion Depth: {:.2f} m".format(L))
print("Time horizon: {:.0f} hours".format(t_final/3600))
print("Final average ion concentration: {:.4f} mol/m³".format(avg_conc_final))
print("Total ion flux (integrated): {:.2e} mol/s".format(flux_integral/L))
print("Effectiveness factor (vs baseline diffusion): {:.1f}% increase".format(
    (avg_conc_final - C0)/C0 * 100))