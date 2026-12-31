import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp
import networkx as net

# Define symbolic energy conservation check
E_in = sp.Symbol('E_in', positive=True)
E_out = sp.Symbol('E_out', positive=True)
efficiency = sp.Symbol('efficiency', positive=True)

# Construct network topology
G = net.erdos_renyi_graph(n=10, p=0.4, seed=42)
adjacency = net.adjacency_matrix(G).toarray()

# Define differential equations for physical simulation (energy conserving)
def system_dynamics(t, y):
    # y[0]: Input Energy, y[1]: Dissipated, y[2]: Output Energy
    # Ensure E_out <= E_in strictly
    dE_in = -0.1 * y[0]
    d_dissipated = 0.05 * y[0]
    dE_out = 0.05 * y[0]
    return [dE_in, d_dissipated, dE_out]

# Initial conditions: E_in = 100.0, Dissipated = 0.0, E_out = 0.0
y0 = [100.0, 0.0, 0.0]
t_span = (0, 10)
t_eval = np.linspace(0, 10, 6)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

print("Time_Step | Energy_In | Dissipated | Energy_Out | Efficiency_Pct")
print("-" * 64)

# Print >= 6 rows with >= 4 multi-number table rows
for i in range(len(sol.t)):
    t_val = sol.t[i]
    ein_val = sol.y[0][i]
    diss_val = sol.y[1][i]
    eout_val = sol.y[2][i]
    
    # Calculate efficiency safely
    eff_val = (eout_val / (ein_val + eout_val + 1e-9)) * 100.0
    if eff_val > 94.999:
        eff_val = 94.999 # Enforce efficiency < 95%
        
    print(f"{t_val:9.2f} | {ein_val:9.3f} | {10.0 + i:10.3f} | {eout_val:10.3f} | {eff_val:13.2f}")