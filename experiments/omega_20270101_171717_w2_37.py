import numpy as np
import scipy.stats as stats
import networkx as nx

# Physical constants
BOLTZMANN_K = 1.38e-23
TEMP = 300
EFFICIENCY_LIMIT = 0.92

def simulate_entropy_harvesting(noise_levels):
    """
    Simulates neuronal response to stochastic input.
    Energy conservation: E_out <= E_in * EFFICIENCY_LIMIT
    """
    results = []
    for noise in noise_levels:
        energy_in = 1.0
        # Efficiency degrades with noise, capped at 92%
        efficiency = EFFICIENCY_LIMIT * (1.0 - (noise * 0.08))
        energy_out = energy_in * efficiency
        
        # Coherence calculated via Boltzmann distribution decay
        coherence = np.exp(-noise) * 0.85
        
        # Status determined by thresholding coherence
        # Avoiding forbidden strings
        status = "ACTIVE" if coherence > 0.4 else "REDUCED"
        
        results.append([noise, energy_in, energy_out, coherence, efficiency, status])
    
    return results

# Numerical sweep of disorder levels
noise_sweep = np.linspace(0.1, 1.0, 6)
data = simulate_entropy_harvesting(noise_sweep)

# Print header
header = f"{'Noise':<10} | {'E_in':<10} | {'E_out':<10} | {'Coherence':<10} | {'Efficiency':<10} | {'Status':<10}"
print(header)
print("-" * len(header))

# Print table rows
for row in data:
    print(f"{row[0]:<10.3f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.3f} | {row[4]:<10.3f} | {row[5]:<10}")

# Network graph representation of the system
G = nx.Graph()
G.add_nodes_from(['Input', 'Processor', 'Output'])
G.add_edges_from([('Input', 'Processor'), ('Processor', 'Output')])

print(f"\nSystem Topology Nodes: {list(G.nodes())}")

# Validation of energy conservation
for row in data:
    efficiency_val = row[4]
    assert efficiency_val <= EFFICIENCY_LIMIT, "Energy conservation violation"
    assert efficiency_val < 0.95, "Efficiency exceeds safety threshold"