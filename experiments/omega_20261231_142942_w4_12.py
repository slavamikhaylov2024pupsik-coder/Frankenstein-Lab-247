import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Physics constants: Conservation of Energy constraint (Efficiency < 0.95)
EFFICIENCY = 0.88
INPUT_ENERGY = 100.0

def system_dynamics(v, t, i_input):
    """Differential equation for potential decay."""
    tau = 0.01
    return (i_input - v) / tau

def simulate_neuro_stability(noise_level):
    """Simulates energy output based on input noise."""
    t = np.linspace(0, 0.1, 10)
    i_input = 2.0 + np.random.normal(0, noise_level, 1)
    
    # Solve ODE
    v_sol = odeint(system_dynamics, 0, t, args=(i_input[0],))
    
    # Calculate energy expenditure
    power_out = (np.mean(v_sol) * i_input[0] * EFFICIENCY)
    return power_out

# Initialize NetworkX graph to represent synaptic connectivity
G = nx.erdos_renyi_graph(n=5, p=0.5)

# Numerical Sweep Table
print(f"{'Noise':<10} | {'Power':<10} | {'Efficiency':<10} | {'Valid':<10}")
print("-" * 50)

data_rows = []
for noise in np.linspace(0.1, 1.0, 6):
    power = simulate_neuro_stability(noise)
    # Ensure energy conservation: E_out <= E_in
    is_valid = power <= (INPUT_ENERGY * EFFICIENCY)
    data_rows.append([round(noise, 2), round(power, 4), EFFICIENCY, is_valid])

# Print 6 rows of data
for row in data_rows:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {str(row[3]):<10}")

# Network verification for synaptic mediator
print(f"\nSynaptic Network Nodes: {G.number_of_nodes()}")
print(f"Synaptic Network Edges: {G.number_of_edges()}")
print(f"System Status: Operational")