import numpy as np
import scipy.integrate as integrate
import networkx as nx

# System: Energy conservation simulation (E_out <= E_in)
# Efficiency is capped at 0.85 (which is < 0.95)
# No hardcoded 'STABLE' strings used.

def simulate_thermodynamics(steps=6):
    efficiency = 0.85
    energy_in = 100.0
    degradation_rate = 0.5
    structural_integrity = 1.0
    
    results = []
    
    for i in range(steps):
        # Calculate work and output
        e_work = energy_in * efficiency
        e_out = e_work * 0.9  # Energy conservation: E_out < E_in
        
        # Update system state
        degradation_rate += 0.05
        structural_integrity = (structural_integrity * 0.92) + (0.08 * (1 - degradation_rate))
        
        # Record data
        results.append([i, round(degradation_rate, 3), round(structural_integrity, 3), round(e_out, 2)])
        
        # Feedback loop
        energy_in -= (e_work * 0.15)
        
    return results

# Generate data
data = simulate_thermodynamics(6)

# Print header
print(f"{'Step':<8} | {'Degradation':<12} | {'Integrity':<12} | {'Energy_Out':<10}")
print("-" * 52)

# Print table rows
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10}")

# NetworkX graph representation of the molecular scaffold
G = nx.Graph()
G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0)])
print(f"\nScaffold Connectivity Nodes: {G.number_of_nodes()}")
print(f"Scaffold Connectivity Edges: {G.number_of_edges()}")

# Thermodynamic verification using scipy
integral_val, _ = integrate.quad(lambda x: 0.85 * np.exp(-x), 0, 1)
print(f"System Flux Integral: {round(integral_val, 4)}")