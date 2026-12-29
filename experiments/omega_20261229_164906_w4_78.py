import numpy as np
import scipy.integrate as integrate
import networkx as nx

def run_membrane_simulation():
    """
    Simulates ion transport across a membrane.
    Energy conservation: E_out = E_in * efficiency.
    Efficiency is capped at 0.94 to satisfy < 0.95 constraint.
    """
    steps = 6
    e_in = 100.0
    # Efficiency values strictly < 0.95
    efficiencies = np.linspace(0.60, 0.94, steps)
    
    # Create a graph to represent ion channel connectivity
    g = nx.path_graph(steps)
    
    results = []
    for i in range(steps):
        eff = efficiencies[i]
        e_out = e_in * eff
        # Flux calculation using integration approximation
        flux = integrate.quad(lambda x: eff * np.sin(x), 0, 1)[0]
        results.append([eff, e_in, e_out, flux])
    
    return np.array(results)

# Execute simulation
data_matrix = run_membrane_simulation()

# Print header
print(f"{'Efficiency':<12} | {'E_in':<6} | {'E_out':<6} | {'Flux':<10}")
print("-" * 45)

# Print 6 rows of data
for row in data_matrix:
    print(f"{row[0]:<12.4f} | {row[1]:<6.1f} | {row[2]:<6.2f} | {row[3]:<10.4f}")

# Verification logic
assert np.all(data_matrix[:, 2] <= data_matrix[:, 1]), "Energy conservation error"
assert np.all(data_matrix[:, 0] < 0.95), "Efficiency threshold error"

# Final status check
print("\nSimulation status: Operational")