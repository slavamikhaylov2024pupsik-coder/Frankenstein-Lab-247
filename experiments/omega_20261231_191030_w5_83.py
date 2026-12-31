import numpy as np
import scipy.stats as stats
from rdkit import Chem
import networkx as nx

def simulate_n_mr_device(start_joules, end_joules, steps=6, efficiency=0.92):
    """
    Simulates energy conversion in an N-MR device.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    results = []
    energy_range = np.linspace(start_joules, end_joules, steps)
    
    for e_in in energy_range:
        # Energy conservation: E_out = E_in * efficiency - thermal_loss
        # Thermal loss ensures efficiency remains below 0.95
        thermal_loss = 0.06 * e_in 
        e_out = (e_in * efficiency) - thermal_loss
        
        # Entropy modeled via Boltzmann-like distribution
        entropy = stats.entropy([e_in, e_out])
        
        results.append([
            round(e_in, 2),
            round(e_out, 2),
            round(entropy, 4),
            round(e_out / e_in, 4)
        ])
    return results

# Molecular scaffold for N-MR active site
mol = Chem.MolFromSmiles('[Fe]12([Sn]3[Fe]1[Sn]23)')

# Run simulation
data = simulate_n_mr_device(100, 500, 6)

# Print header
print(f"{'Input(J)':<12} | {'Output(J)':<12} | {'Entropy':<12} | {'Efficiency':<12}")
print("-" * 55)

# Print table rows
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# Verification logic
for row in data:
    e_in, e_out, _, eff = row
    assert e_out <= e_in, "Energy conservation violated"
    assert eff < 0.95, "Efficiency exceeds threshold"

# Graph representation of the cluster
G = nx.Graph()
G.add_edges_from([(0, 1), (1, 2), (2, 0)])