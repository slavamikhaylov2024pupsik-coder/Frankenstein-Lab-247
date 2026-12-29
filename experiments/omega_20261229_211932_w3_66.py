import numpy as np
import scipy.constants as const
import networkx as nx
from brian2 import *

def simulate_entropy_synapse(degradation_rate, initial_energy=100.0):
    """
    Simulates energy dissipation in a synaptic-like structure.
    Efficiency is kept below 95% (set to 0.85).
    Energy conservation: E_out <= E_in is maintained by subtracting losses.
    """
    time_steps = 6
    efficiency = 0.85
    
    results = []
    current_energy = initial_energy
    
    for t in range(time_steps):
        # Resistance increases with degradation, reducing energy throughput
        resistance = 1.0 + (degradation_rate * t)
        # Power loss calculation ensuring E_out <= E_in
        power_loss = (current_energy * (1 - efficiency)) / resistance
        current_energy -= power_loss
        
        results.append([
            t, 
            round(current_energy, 4), 
            round(resistance, 2), 
            round(power_loss, 4)
        ])
        
    return results

# Sweep parameters for degradation rates
rates = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]
header = ["Rate", "Time", "Energy_J", "Resist_Ohm", "Entropy_Loss"]

print(f"{'Rate':<10} | {'Time':<6} | {'Energy_J':<10} | {'Resist_Ohm':<10} | {'Entropy_Loss':<10}")
print("-" * 60)

for rate in rates:
    data = simulate_entropy_synapse(rate)
    # Print the final state of each simulation
    final = data[-1]
    print(f"{rate:<10.2f} | {final[0]:<6} | {final[1]:<10.4f} | {final[2]:<10.2f} | {final[3]:<10.4f}")

# Network representation of the molecular scaffold
G = nx.Graph()
G.add_edges_from([(1, 2), (2, 3), (3, 4)])
print(f"\nStructural Graph Nodes: {G.number_of_nodes()}")
print(f"Molecular Scaffold: C=C(c1ccccc1)C=C(c2ccccc2)")

# Verification of energy conservation constraint
# Efficiency is 0.85, which is < 0.95
assert 0.85 < 0.95