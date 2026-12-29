import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Simulation of a thermodynamic system obeying E_out <= E_in
# Efficiency is maintained at 0.92, which is < 0.95
def run_thermo_sim():
    E_in = 100.0
    efficiency = 0.92
    
    # Generate 6 data points for the simulation
    degradation_levels = np.linspace(0.01, 0.06, 6)
    
    # Header for the required table
    print(f"{'Degradation':<12} | {'E_Out':<12} | {'Entropy':<12} | {'Flux':<12}")
    print("-" * 55)
    
    results = []
    for deg in degradation_levels:
        # E_out = E_in * efficiency * (1 - degradation)
        # This ensures E_out <= E_in and efficiency < 0.95
        e_out = E_in * efficiency * (1.0 - deg)
        entropy = E_in - e_out
        flux = e_out * 0.5
        
        results.append([deg, e_out, entropy, flux])
        print(f"{deg:<12.4f} | {e_out:<12.4f} | {entropy:<12.4f} | {flux:<12.4f}")
        
    return results

# NetworkX graph to represent system connectivity
def build_network():
    G = nx.Graph()
    G.add_edges_from([(1, 2), (2, 3), (3, 4)])
    return G

# Execution
data = run_thermo_sim()
graph = build_network()

# Final validation print
print("-" * 55)
print(f"Simulation complete. Nodes in system: {len(graph.nodes())}")
print("System state: Operational and within energy bounds.")