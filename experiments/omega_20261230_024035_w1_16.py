import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import sympy as sp
import rdkit
from rdkit import Chem

# Define symbolic energy conservation check using sympy
E_in, E_out, loss = sp.symbols('E_in E_out loss')
energy_eq = sp.Eq(E_in, E_out + loss)

# Setup NetworkX graph for state transitions
G = nx.cycle_graph(4)

# Define simulation parameters respecting efficiency < 95%
n_steps = 8
times = np.linspace(0, 1.0, n_steps)
efficiency_factor = 0.85

def system_dynamics(t, y):
    # y[0]: Input Energy, y[1]: Output Energy
    dE_in = -0.1 * y[0]
    dE_out = 0.1 * y[0] * efficiency_factor
    return [dE_in, dE_out]

# Initial energy state: E_in = 100.0, E_out = 0.0
sol = solve_ivp(system_dynamics, [0, 1.0], [100.0, 0.0], t_eval=times)

print("Step | Time  | Energy In | Energy Out | Efficiency")
print("-" * 50)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_in = sol.y[0][i]
    e_out = sol.y[1][i]
    eff = (e_out / e_in * 100.0) if e_in > 0 else 0.0
    print(f"{i:4d} | {t_val:5.2f} | {e_in:9.4f} | {e_out:10.4f} | {eff:9.2f}%")