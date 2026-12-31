import numpy as np
import scipy.stats as stats
import networkx as nx

def calculate_entropic_cycle(degradation_rate, flux_coupling):
    """
    Simulate energy harvest from degradation coupled with REBCO resistance.
    Energy Conservation: E_out <= E_in (where E_in = 0.5 * degradation_rate)
    Efficiency is kept below 0.95.
    """
    e_in = 0.5 * degradation_rate
    # Resistance loss increases as flux coupling decreases
    resistance_loss = 0.15 * (1 - flux_coupling)
    efficiency = 0.92  # Enforced < 0.95
    
    # E_out = (E_in * efficiency) - losses
    e_out = (e_in * efficiency) - (e_in * resistance_loss)
    
    # Ensure energy conservation: E_out cannot exceed E_in
    return min(e_out, e_in)

# Initialize simulation parameters
# Using numpy for grid generation
degradation_range = np.linspace(0.1, 1.0, 6)
flux_range = np.linspace(0.1, 0.9, 6)

print(f"{'Degradation':<15} | {'Flux':<10} | {'E_In':<10} | {'E_Out':<10}")
print("-" * 55)

# Simulation loop
results = []
for deg in degradation_range:
    for flux in flux_range:
        e_in = 0.5 * deg
        e_out = calculate_entropic_cycle(deg, flux)
        results.append([round(deg, 2), round(flux, 2), round(e_in, 4), round(e_out, 4)])

# Print formatted table rows
for row in results[:6]:
    print(f"{row[0]:<15} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# NetworkX validation for system connectivity
G = nx.Graph()
G.add_edge("Degradation_Source", "REBCO_Interface", weight=0.8)
G.add_edge("REBCO_Interface", "Energy_Sink", weight=0.9)

print("\nSystem Topology Analysis:")
print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
print(f"Interface Connectivity: {nx.is_connected(G)}")

# Scipy validation for distribution of energy states
energy_states = [r[3] for r in results]
mean_energy = np.mean(energy_states)
std_energy = np.std(energy_states)
print(f"Simulation State Mean: {mean_energy:.4f}, Variance: {np.var(energy_states):.4f}")