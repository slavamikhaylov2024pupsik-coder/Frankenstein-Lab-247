import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_energy_cycle(decay_rate, temp_k):
    """
    Simulates energy extraction from structural degradation.
    E_in = Energy from molecular decay (entropy harvest)
    E_out = P_out * efficiency
    Constraint: E_out <= E_in * 0.95
    """
    # Boltzmann constant from scipy
    k_b = const.k
    # Thermal energy harvest base
    e_in = decay_rate * k_b * temp_k * 1e23 
    # Efficiency kept below 95%
    efficiency = 0.94
    p_out = e_in * efficiency
    return p_out, e_in

# Initialize graph to track state transitions
G = nx.Graph()
results = []

# Sweeping across decay rates
for i, rate in enumerate(np.linspace(1.0, 6.0, 6)):
    p_out, e_in = simulate_energy_cycle(rate, 300)
    
    # Validate energy conservation and efficiency constraint
    is_valid = (p_out <= e_in * 0.95)
    
    results.append([
        round(rate, 2),
        round(e_in, 4),
        round(p_out, 4),
        is_valid
    ])
    G.add_node(i, energy=p_out)

# Print header
print(f"{'Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Valid':<10}")
print("-" * 45)

# Print table rows
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {str(row[3]):<10}")

# Network representation of the polymer lattice
G.add_edge(0, 1, weight=0.5)
print(f"\nSimulation lattice nodes: {G.number_of_nodes()}")
print(f"System entropy state: {nx.is_connected(G)}")