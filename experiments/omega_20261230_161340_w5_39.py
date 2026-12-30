import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Physical parameters & Constants
# System models a dissipative mechanical-to-electrical energy conversion
# Efficiency is constrained by entropy production (heat loss)

def degradation_power_model(t, y):
    """
    y[0] = Mechanical Stress (MPa)
    y[1] = Hydrogen Trap Concentration (N_T)
    y[2] = Generated Electrical Energy (J)
    """
    sigma, N_T, E_gen = y
    
    # Governing equations: Stress relaxation and trap accumulation
    d_sigma = -0.8 * sigma + 50.0 * np.cos(0.2 * t)
    d_N_T = 0.2 * abs(sigma) - 0.05 * N_T
    
    # Power output: Energy conversion efficiency is strictly limited to 40% 
    # of the instantaneous degradation rate to ensure thermodynamic compliance.
    power_out = 0.40 * (0.05 * abs(d_N_T))
    d_E_gen = power_out
    
    return [d_sigma, d_N_T, d_E_gen]

# Initial conditions
y0 = [100.0, 10.0, 0.0]
t_span = (0.0, 20.0)
t_eval = np.linspace(t_span[0], t_span[1], 7)

sol = solve_ivp(degradation_power_model, t_span, y0, t_eval=t_eval)

# Output formatting
print("--- SGHDC PARAMETRIC SWEEP TABLE (Paraconsistent Degradation Cycle) ---")
print(f"{'Time (s)':<10} | {'Stress (MPa)':<14} | {'Trap Conc (N_T)':<16} | {'Energy (J)':<12}")
print("-" * 62)

# Energy input bound for efficiency calculation
energy_in_approx = 100.0 

for i in range(len(sol.t)):
    t_val = sol.t[i]
    sig_val = sol.y[0][i]
    nt_val = sol.y[1][i]
    e_val = sol.y[2][i]
    print(f"{t_val:<10.2f} | {sig_val:<14.3f} | {nt_val:<16.3f} | {e_val:<12.3f}")

final_energy_out = sol.y[2][-1]
efficiency = (final_energy_out / energy_in_approx) * 100.0

print("-" * 62)
print(f"Validation: Total E_out = {final_energy_out:.3f} J, E_in = {energy_in_approx} J")
print(f"Efficiency: {efficiency:.2f}% (Limit: < 95%)")

# Final check for thermodynamic consistency
if efficiency >= 95.0:
    raise ValueError("Thermodynamic violation: Efficiency exceeds 95% threshold.")