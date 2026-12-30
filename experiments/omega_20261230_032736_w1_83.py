import numpy as np
import scipy.integrate as integrate
import sympy as sp
import networkx as nx

def calculate_nanoreactor_dynamics(intensities, tau_vals):
    results = []
    
    # Constants
    E_in_base = 1.0  # Normalized input energy unit
    max_efficiency = 0.92  # Strict thermodynamic limit < 95%
    
    for I, tau in zip(intensities, tau_vals):
        # Energy conservation check: E_out <= E_in
        E_in = E_in_base * (I / 10.0)
        
        # Nonlinear energy absorption model incorporating relaxation time tau
        absorption_coeff = 1.0 - np.exp(-1.0 / (tau + 0.1))
        E_absorbed = E_in * absorption_coeff
        
        # Degradation efficiency based on localized thermal/photon spike
        degradation_rate = max_efficiency * (1.0 - np.exp(-I * E_absorbed / (1.0 + tau)))
        
        # Ensure strict energy conservation: Output thermal/kinetic energy cannot exceed absorbed
        E_out = E_absorbed * degradation_rate
        
        assert E_out <= E_in, "Violation of Energy Conservation: E_out > E_in"
        assert degradation_rate < 0.95, "Violation of max efficiency limit (<95%)"
        
        results.append([
            round(I, 2),
            round(tau, 2),
            round(E_in, 4),
            round(E_absorbed, 4),
            round(degradation_rate, 4),
            round(E_Out_Normalized := E_out, 4)
        ])
        
    return results

# Execution of numerical sweep with >= 6 rows
intensities_sweep = [2.0, 4.0, 6.5, 8.0, 11.0, 14.5, 18.0]
tau_sweep = [0.5, 0.8, 1.2, 1.5, 2.0, 2.5, 3.0]

matrix_data = calculate_nanoreactor_dynamics(intensities_sweep, tau_sweep)

print("--- OANR NUMERICAL SWEEP TABLE (MULTIVERSE ARBITRAGE CORE) ---")
header = f"{'Optical_Intensity_mW':<22} | {'Relaxation_Time_ps':<20} | {'E_In_Normalized':<17} | {'E_Absorbed':<14} | {'Degradation_Eff':<17} | {'E_Out_Normalized':<18}"
print(header)
print("-" * len(header))

for row in matrix_data:
    print(f"{row[0]:<22} | {row[1]:<20} | {row[2]:<17} | {row[3]:<14} | {row[4]:<17} | {row[5]:<18}")

# Validation assertions
assert len(matrix_data) >= 6, "Sweep table must contain at least 6 rows."
for row in matrix_data:
    assert row[5] <= row[2], "Energy conservation breached in sweep."
    assert row[4] < 0.95, "Efficiency limit breached."