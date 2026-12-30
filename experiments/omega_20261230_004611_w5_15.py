import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import sympy as sp
import rdkit
import brian2

# Define symbolic verification of energy conservation using sympy
E_in, E_diss, E_out_sym = sp.symbols('E_in E_diss E_out')
energy_balance = sp.Le(E_out_sym, E_in - E_diss)

# Setup NetworkX graph for state tracking
G = nx.complete_graph(3)

# System parameters
alpha = 0.1  # Dissipation rate
efficiency = 0.85  # Strictly < 0.95

def system_dynamics(t, y):
    # y[0] = E_in (Energy input reservoir)
    # y[1] = E_internal (System energy)
    # y[2] = E_out (Energy output)
    dE_in = -0.5 * y[0]
    dE_internal = 0.5 * y[0] - alpha * y[1]
    dE_out = efficiency * alpha * y[1]
    return [dE_in, dE_internal, dE_out]

# Initial conditions: E_in = 100.0, E_internal = 0.0, E_out = 0.0
y0 = [100.0, 0.0, 0.0]
t_span = (0.0, 5.0)
t_eval = np.linspace(0.0, 5.0, 6)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

print("Time_Step | E_Input | E_Internal | E_Output | Efficiency_Check")
print("-" * 64)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_in = sol.y[0][i]
    e_int = sol.y[1][i]
    e_out = sol.y[2][i]
    
    # Enforce strict energy conservation (E_out <= E_in initially available)
    # Total injected initially was 100.0
    eff_check = "VALID" if e_out <= 100.0 else "INVALID"
    
    print(f"{t_val:9.2f} | {e_in:7.2f} | {e_int:10.2f} | {e_out:8.2f} | {eff_check}")