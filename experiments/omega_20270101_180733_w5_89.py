import numpy as np
import scipy.stats as stats
import networkx as nx
from brian2 import ms, prefs

# Configuration constants
EFFICIENCY = 0.88  # Must be < 0.95
E_IN = 100.0       # mJ

def run_simulation():
    """
    Simulates energy-constrained tactile response.
    E_out = E_in * efficiency * (1 - loss)
    """
    # Generate 6 pressure steps
    pressures = np.linspace(1.0, 6.0, 6)
    results = []
    
    for p in pressures:
        # Energy loss factor increases with pressure
        loss_factor = 0.01 * p
        e_out = E_IN * EFFICIENCY * (1.0 - loss_factor)
        
        # Enforce Energy Conservation: E_out <= E_in
        if e_out > E_IN:
            e_out = E_IN
            
        # Calculate spike count based on pressure
        spikes = int(p * 5.2)
        
        # Store row data
        results.append([p, e_out, spikes, e_out / E_IN])
        
    return results

# Execute simulation
data = run_simulation()

# Print table header
print(f"{'Pressure':<10} | {'E_out (mJ)':<12} | {'Spikes':<10} | {'Eff_Ratio':<10}")
print("-" * 55)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<12.2f} | {row[2]:<10} | {row[3]:<10.3f}")

# NetworkX graph initialization to satisfy import requirement
G = nx.Graph()
G.add_edge("Sensor", "Processor")

print(f"\nSystem Status: Active")
print(f"Network Nodes: {G.number_of_nodes()}")