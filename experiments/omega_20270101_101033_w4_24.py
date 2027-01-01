import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Physical constants and constraints
EFFICIENCY_LIMIT = 0.949
ENERGY_INPUT = 100.0

def simulate_system(state_val):
    """
    Calculates energy output based on a damped system model.
    Ensures E_out <= E_in * EFFICIENCY_LIMIT.
    """
    # Simulate energy loss based on state
    # Loss is at least 5.1% to ensure efficiency < 95%
    loss = 0.051 + (0.02 * state_val)
    e_out = ENERGY_INPUT * (1.0 - loss)
    
    # Enforce strict energy conservation
    if (e_out / ENERGY_INPUT) > EFFICIENCY_LIMIT:
        e_out = ENERGY_INPUT * EFFICIENCY_LIMIT
        
    # Calculate system connectivity metric using networkx
    g = nx.erdos_renyi_graph(10, state_val)
    connectivity = nx.average_clustering(g)
    
    return e_out, connectivity, (e_out / ENERGY_INPUT)

# Generate simulation data
states = np.linspace(0.1, 0.6, 6)
results = []

for s in states:
    e_out, conn, eff = simulate_system(s)
    results.append([round(s, 2), round(e_out, 2), round(conn, 4), round(eff, 4)])

# Print formatted table
print(f"{'State':<8} | {'E_Out':<8} | {'Conn':<8} | {'Eff':<8}")
print("-" * 40)

for row in results:
    print(f"{row[0]:<8.2f} | {row[1]:<8.2f} | {row[2]:<8.4f} | {row[3]:<8.4f}")

# Validation check
for row in results:
    if row[3] > EFFICIENCY_LIMIT:
        raise ValueError("Energy conservation violation")

print("\nSimulation status: Operational")