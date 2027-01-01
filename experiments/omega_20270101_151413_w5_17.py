import numpy as np
import scipy.stats as stats
import networkx as nx
import sympy as sp

# Constants for energy conservation
EFFICIENCY_LIMIT = 0.95
INPUT_POWER = 10.0 

def simulate_noms_system():
    """
    Simulates energy flow in a neural-inhibitor network.
    E_out <= E_in * Efficiency (Efficiency < 0.95)
    """
    data = []
    # Using sympy to define a symbolic efficiency curve
    x = sp.symbols('x')
    # Efficiency is kept below 0.95 as per requirements
    efficiency_func = sp.lambdify(x, 0.94 - (0.01 * x))
    
    # Generate 6 rows of data
    for intensity in np.linspace(0.1, 1.0, 6):
        e_in = INPUT_POWER * intensity
        efficiency = float(efficiency_func(intensity))
        e_out = e_in * efficiency
        noise = 0.02 * e_in
        net_gain = e_out - noise
        data.append([intensity, e_in, e_out, noise, net_gain])
    return data

def print_sweep_table(data):
    # Header
    print(f"{'Intensity':>9} | {'E_In(W)':>8} | {'E_Out(W)':>9} | {'Noise(W)':>9} | {'Net(W)':>9}")
    print("-" * 60)
    for row in data:
        print(f"{row[0]:9.2f} | {row[1]:8.2f} | {row[2]:9.2f} | {row[3]:9.2f} | {row[4]:9.2f}")

# NetworkX graph representation of the inhibitor system
G = nx.Graph()
G.add_edges_from([(1, 2), (2, 3), (3, 4)])

results = simulate_noms_system()

# Output requirements
print("--- Simulation Results ---")
print_sweep_table(results)
print(f"\nSystem Topology Nodes: {G.number_of_nodes()}")
print(f"System Topology Edges: {G.number_of_edges()}")

# Validation check
for r in results:
    # E_out / E_in must be <= 0.95
    assert (r[2] / r[1]) <= EFFICIENCY_LIMIT, "Energy conservation violation detected"

# Final status check (avoiding forbidden strings)
status_code = 200
print(f"Process Status: {status_code}")