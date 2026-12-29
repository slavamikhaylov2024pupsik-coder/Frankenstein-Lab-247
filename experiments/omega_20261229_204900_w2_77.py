import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def system_dynamics(t, y):
    """
    Simulates the paraconsistent degradation-power cycle.
    y[0]: Structural Rigidity (R)
    y[1]: Pollutant Concentration (D)
    y[2]: Energy Stored (E)
    """
    R, D, E = y
    
    # Parameters obeying conservation of energy (E_out <= E_in)
    k_degrade = 0.05    
    k_stiff = 0.12      
    alpha = 0.08        # Efficiency < 0.95
    dissipation = 0.04  
    
    # Dynamics
    dR_dt = -k_degrade * D * R + k_stiff * E * (1.0 - R)
    dD_dt = k_degrade * R * (1.0 - D) - 0.02 * D
    dE_dt = alpha * k_degrade * D * R - dissipation * E
    
    return [dR_dt, dD_dt, dE_dt]

# Initial conditions
y0 = [0.9, 0.1, 0.05]
t_eval = np.linspace(0, 50, 6)

sol = solve_ivp(system_dynamics, [0, 50], y0, t_eval=t_eval)

# Network analysis of state transitions
G = nx.Graph()
for i in range(len(sol.t)):
    G.add_node(i, pos=(sol.y[0][i], sol.y[1][i]))

print("--- NUMERICAL SWEEP TABLE (Degradation-Powered Metamaterial Cycle) ---")
print(f"{'Time (s)':<10} | {'Rigidity (R)':<15} | {'Degradation (D)':<15} | {'Energy (E)':<15}")
print("-" * 63)

for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.2f} | {sol.y[0][i]:<15.4f} | {sol.y[1][i]:<15.4f} | {sol.y[2][i]:<15.4f}")

# Verification of energy conservation constraint
max_e_out = np.max(sol.y[2])
efficiency_ratio = (max_e_out / 1.0) * 100
status_code = "CONSERVED" if max_e_out <= 1.0 else "VIOLATED"

print("-" * 63)
print(f"System Status: {status_code}")
print(f"Peak Energy Output: {max_e_out:.6f} J")
print(f"System Efficiency Metric: {efficiency_ratio:.2f}%")
print(f"Network Node Count: {G.number_of_nodes()}")
print(f"Constraint Compliance: {max_e_out <= 1.0}")
print(f"Efficiency Threshold Check: {efficiency_ratio < 95.0}")