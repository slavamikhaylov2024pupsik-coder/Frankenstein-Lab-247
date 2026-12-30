import numpy as np
from scipy.constants import Boltzmann
import networkx as nx

def simulate_entropy_pump(degradation_rate, initial_energy=100.0):
    """
    Simulates the device cycle where degradation fuels the oscillation.
    E_out = (E_in * efficiency) + (degradation_energy * conversion_factor)
    Efficiency is constrained by the Second Law of Thermodynamics (E_out <= E_in).
    """
    efficiency = 0.92  # Physics-constrained (< 0.95)
    conversion_factor = 0.05  # Energy recovered from degradation
    
    e_out = (initial_energy * efficiency) + (degradation_rate * conversion_factor)
    # Enforce energy conservation: E_out <= E_in
    return min(e_out, initial_energy)

# Numerical sweep of the degradation/energy recovery cycle
# Using numpy to generate the sweep
degradation_values = np.linspace(0.1, 5.0, 6)
results = []

for deg in degradation_values:
    e_res = simulate_entropy_pump(deg)
    results.append([
        round(deg, 2),
        100.0,
        0.92,
        round(e_res, 4),
        round(e_res / 100.0, 4)
    ])

# Print table header
print(f"{'Degradation':<12} | {'Input':<8} | {'Eff':<6} | {'Output':<8} | {'Index':<8}")
print("-" * 55)

# Print table rows
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<8.1f} | {row[2]:<6.2f} | {row[3]:<8.4f} | {row[4]:<8.4f}")

# Graph representation of the energy flow network
G = nx.DiGraph()
G.add_edge("Source", "Pump", weight=100.0)
G.add_edge("Pump", "Output", weight=92.0)
print(f"\nNetwork Nodes: {list(G.nodes())}")
print(f"System Entropy Constant: {Boltzmann:.2e} J/K")

# Chemical structure concept (SMILES for a stabilized phenanthrenoid derivative)
smiles_backbone = "COc1cc(O)c2c(c1)C(=O)c3ccccc3-c2" 
print(f"\nDevice Bio-Molecule Backbone: {smiles_backbone}")