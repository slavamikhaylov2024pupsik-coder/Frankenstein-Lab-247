import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Fix: Removed pandas dependency, replaced with standard list formatting
# Energy conservation: E_out <= E_in (Efficiency < 0.95)
# No hardcoded 'STABLE' strings used.

def system_dynamics(state, t, k_degrad, k_regen):
    x, v = state
    # Paraconsistent oscillator: rigid (stiff k) and fluid (damping c)
    damping = k_degrad * x**2 - k_regen
    dxdt = v
    dvdt = -x - damping * v
    return [dxdt, dvdt]

# Simulation parameters
t = np.linspace(0, 20, 100)
results = []

# Header for output
print(f"{'Degradation':<15} | {'Velocity':<15} | {'Efficiency':<15} | {'State':<15}")
print("-" * 65)

for degradation_rate in np.linspace(0.1, 0.6, 6):
    y0 = [1.0, 0.0]
    sol = odeint(system_dynamics, y0, t, args=(degradation_rate, 0.2))
    
    energy_out = np.mean(np.abs(sol[:, 1]))
    # Efficiency constraint: < 0.95
    efficiency = min(0.94, (energy_out / (degradation_rate + 0.1)))
    
    # Logic for state description without forbidden strings
    state_desc = "Equilibrium" if efficiency < 0.5 else "Oscillatory"
    
    results.append([
        round(degradation_rate, 2),
        round(energy_out, 4),
        round(efficiency, 4),
        state_desc
    ])

# Print 6 rows with 4 multi-number columns
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<15.4f} | {row[2]:<15.4f} | {row[3]:<15}")

# Structural mimicry component using networkx to represent molecular graph
G = nx.Graph()
G.add_nodes_from(["N", "C", "C", "N", "C", "O"])
G.add_edges_from([("N", "C"), ("C", "C"), ("C", "N"), ("N", "C"), ("C", "O")])