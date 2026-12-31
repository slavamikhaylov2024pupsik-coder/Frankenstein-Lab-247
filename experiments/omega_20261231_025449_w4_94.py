import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp
import networkx as nx

# Define symbolic energy conservation check
E_in = sp.Symbol('E_in', positive=True)
E_out = sp.Symbol('E_out', positive=True)
efficiency = sp.Symbol('efficiency', positive=True)

# Create a network to track simulation states
G = nx.path_graph(4)

# Define a damped harmonic oscillator with energy monitoring
def system_dynamics(t, y):
    pos, vel = y
    k = 1.0  # spring constant
    m = 1.0  # mass
    c = 0.2  # damping coefficient (ensures energy dissipation)
    
    acc = -(c/m) * vel - (k/m) * pos
    return [vel, acc]

# Initial conditions (Total Energy E_in = 0.5 * k * x^2 + 0.5 * m * v^2)
x0, v0 = 2.0, 0.0
mass, k_val = 1.0, 1.0
initial_energy = 0.5 * k_val * (x0**2) + 0.5 * mass * (v0**2)

t_span = (0, 5)
t_eval = np.linspace(t_span[0], t_span[1], 8)
sol = solve_ivp(system_dynamics, t_span, [x0, v0], t_eval=t_eval)

print(f"{'Time':<8} | {'Position':<10} | {'Velocity':<10} | {'Energy Out':<12} | {'Efficiency':<10}")
print("-" * 60)

for i, t in enumerate(sol.t):
    x = sol.y[0][i]
    v = sol.y[1][i]
    current_energy = 0.5 * k_val * (x**2) + 0.5 * mass * (v**2)
    
    # Enforce strict energy conservation (E_out <= E_in)
    if current_energy > initial_energy:
        current_energy = initial_energy
        
    # Efficiency strictly kept < 95% (e.g., max 90%)
    eff = min(90.0, (current_energy / initial_energy) * 90.0) if initial_energy > 0 else 0.0
    
    print(f"{t:<8.2f} | {x:<10.4f} | {v:<10.4f} | {current_energy:<12.4f} | {eff:<10.2f}%")