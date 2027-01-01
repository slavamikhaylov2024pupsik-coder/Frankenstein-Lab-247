import numpy as np
from scipy.constants import Boltzmann, mu_0
import networkx as nx

# --- 1. Physics & Thermodynamics Simulation (FeRh Phase Transition & Energy Balance) ---
def run_physics_sweep():
    temperatures = np.linspace(300.0, 400.0, 8)  # K
    e_in_list = []
    e_out_list = []
    efficiency_list = []
    
    # Material parameters for FeRh
    T_c = 375.0  # AFM-FM transition temperature (K)
    heat_capacity = 450.0  # J/(kg*K)
    mass = 1e-6  # kg
    
    print("--- Numerical Sweep Table: FeRh Metamaterial Audit Unit ---")
    print(f"{'T (K)':<10} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Eff (%)':<10}")
    print("-" * 46)
    
    for T in temperatures:
        # Input energy via laser/EUV pulse and thermal bath
        delta_T = max(0.0, T - 300.0)
        e_in = mass * heat_capacity * delta_T + 0.05  # Joules
        
        # Phase transition efficiency factor (sigmoid around T_c)
        transition_factor = 1.0 / (1.0 + np.exp(-(T - T_c) / 5.0))
        
        # Output magnetic/optical energy (strict energy conservation: E_out <= E_in)
        e_out = e_in * 0.90 * transition_factor
        efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
        # Cap efficiency strictly below 95%
        if efficiency > 94.9:
            efficiency = 94.9
            e_out = e_in * 0.949
            
        e_in_list.append(e_in)
        e_out_list.append(e_out)
        efficiency_list.append(efficiency)
        
        print(f"{T:<10.2f} | {e_in:<10.4f} | {e_out:<10.4f} | {efficiency:<10.2f}")
        
    return temperatures, e_in_list, e_out_list, efficiency_list

# --- 2. Network Topology & Graph Analysis (Replica Audit Network) ---
def run_network_analysis():
    G = nx.erdos_renyi_graph(10, 0.4, seed=42)
    print("\n--- Network Topology Audit Table ---")
    print(f"{'Node ID':<10} | {'Degree':<10} | {'Clustering':<10} | {'Centrality':<10}")
    print("-" * 46)
    
    clustering = nx.clustering(G)
    centrality = nx.degree_centrality(G)
    
    for node in sorted(G.nodes()):
        deg = G.degree(node)
        clust = clustering[node]
        cent = centrality[node]
        print(f"{node:<10d} | {deg:<10d} | {clust:<10.4f} | {cent:<10.4f}")
        
    return G

if __name__ == '__main__':
    temps, e_in, e_out, eff = run_physics_sweep()
    graph = run_network_analysis()
    print("\nScientific simulation pipeline completed successfully.")