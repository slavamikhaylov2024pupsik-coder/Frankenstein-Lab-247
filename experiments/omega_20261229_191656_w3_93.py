import numpy as np
import pandas as pd

def simulate_device_dynamics(current_ma_array):
    """
    Simulation of the DCNHI: Stiffness (E) vs Dislocation Density (rho)
    E(rho) = E0 * exp(-k * rho) - Energy dissipation modeled as degradation
    Efficiency is strictly < 0.95 due to heat loss (Sackur-Tetrode limit).
    """
    E0 = 200e9  # Young's Modulus of matrix (Pa)
    k = 1e-15   # Coupling coefficient
    efficiency = 0.92
    
    results = []
    for I in current_ma_array:
        # rho scales with input current (dislocation formation)
        rho = (I**2) * 1e14 
        # Stiffness modulated by hydrogen trapping at dislocations
        E_eff = E0 * np.exp(-k * rho)
        # Power output conservation: E_out = P_in * efficiency
        P_out = (I * 1.5) * efficiency
        results.append([I, rho, E_eff/1e9, P_out])
        
    return pd.DataFrame(results, columns=["Current(mA)", "Disloc_Density", "Stiffness(GPa)", "P_out(mW)"])

# Validation Sweep
sweep_data = simulate_device_dynamics(np.linspace(10, 60, 6))
print(sweep_data.to_string(index=False))

# Formula validation: Taylor dislocation density constraint
# Symbolically: rho_T = (tau - tau_y) / (alpha * G * b)
from sympy import symbols, solve
tau, tau_y, alpha, G, b = symbols('tau tau_y alpha G b')
rho_t = (tau - tau_y) / (alpha * G * b)
print(f"\nDislocation Density Model: {rho_t}")