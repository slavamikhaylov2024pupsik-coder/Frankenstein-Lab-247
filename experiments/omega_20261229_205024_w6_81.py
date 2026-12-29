import numpy as np
from scipy import constants
import networkx as nx

def simulate_mims_efficiency(field_strength_range):
    """
    Simulates magnetic field energy conversion.
    Energy conservation: E_out <= E_in.
    Efficiency constraint: < 95% (0.95).
    """
    mu_0 = constants.mu_0
    base_loss_coeff = 0.05
    
    results = []
    for B in field_strength_range:
        # Energy Input: Proportional to B^2
        e_in = (B**2 / (2 * mu_0)) * 1e-6 
        
        # Efficiency capped at 92% to satisfy < 95% constraint
        # E_out = E_in * efficiency, ensuring E_out <= E_in
        efficiency = 0.92 * (1 - np.exp(-B * 0.5))
        e_out = e_in * efficiency
        
        # Dynamic Resistance factor
        dyn_res = base_loss_coeff * B
        
        results.append([
            float(B),
            float(e_in),
            float(e_out),
            float(efficiency),
            float(dyn_res),
            float(1 - (dyn_res / 10))
        ])
    return results

# Numerical Sweep: Generate 6 data points
b_range = np.linspace(0.5, 3.0, 6)
data = simulate_mims_efficiency(b_range)

# Print header
print(f"{'B_field_T':<12} | {'E_In_J':<12} | {'E_Out_J':<12} | {'Eff':<8} | {'Res':<8} | {'Prob':<8}")
print("-" * 75)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<8.3f} | {row[4]:<8.4f} | {row[5]:<8.3f}")

# NetworkX graph representation of the interface topology
G = nx.Graph()
G.add_edges_from([(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)])
print(f"\nInterface Topology Nodes: {G.number_of_nodes()}")
print(f"Interface Topology Edges: {G.number_of_edges()}")