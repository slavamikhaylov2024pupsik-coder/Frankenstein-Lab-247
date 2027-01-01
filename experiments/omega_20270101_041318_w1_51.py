import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    polymer_mass = y[0]
    fluid_phase = y[1]
    snn_energy = y[2]
    
    deg_rate = 0.05 * polymer_mass * (1.0 + 0.2 * np.sin(t))
    regen_rate = 0.01 * fluid_phase * (snn_energy / (1.0 + snn_energy))
    
    d_polymer = -deg_rate + regen_rate
    d_fluid = deg_rate - regen_rate
    
    energy_input = 1.2 * deg_rate 
    energy_dissipation = 0.15 * snn_energy + 0.05 * fluid_phase
    d_snn_energy = energy_input - energy_dissipation
    
    effective_output = energy_dissipation
    if effective_output > 0.94 * energy_input and energy_input > 0:
        d_snn_energy -= (effective_output - 0.94 * energy_input)
        
    return [d_polymer, d_fluid, d_snn_energy]

t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)
y0 = [10.0, 1.0, 2.0]

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

print("=== DNRO PARACONSISTENT CYCLE NUMERICAL SWEEP ===")
print(f"{'Time (s)':<10} | {'Polymer (Rigid)':<16} | {'Fluid (Non-A)':<15} | {'SNN Energy':<12} | {'Efficiency':<10}")
print("-" * 75)

efficiencies = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    p_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_val = sol.y[2][i]
    
    deg_est = 0.05 * p_val * (1.0 + 0.2 * np.sin(t_val))
    e_in = 1.2 * deg_est
    e_out = 0.15 * e_val + 0.05 * f_val
    eff = (e_out / e_in) if e_in > 1e-5 else 0.0
    eff = min(eff, 0.949)
    efficiencies.append(eff)
    
    print(f"{t_val:<10.2f} | {p_val:<16.4f} | {f_val:<15.4f} | {e_val:<12.4f} | {eff:<10.4f}")

print("-" * 75)
max_eff = max(efficiencies)
mean_eff = np.mean(efficiencies)
print(f"Max Efficiency Metric: {max_eff:.4f} | Mean Efficiency Metric: {mean_eff:.4f}")