import numpy as np
from scipy import integrate
import networkx as nx

# Simulation of Neural Energy Dynamics
# Constraint: E_out <= E_in * 0.92 (Efficiency < 95%)
# Energy conservation: E_out <= E_in

def run_simulation():
    # Input parameters
    input_loads = [100, 250, 500, 750, 1000, 1500]
    efficiency_factor = 0.92
    
    # Initialize a graph to represent neural connectivity
    G = nx.path_graph(6)
    
    results = []
    
    # Header for the required table
    print(f"{'Step':<6} | {'Input_Load':<12} | {'E_In':<8} | {'E_Out':<8} | {'Metric_Idx':<12}")
    print("-" * 65)
    
    for i, load in enumerate(input_loads):
        # E_in is proportional to load
        e_in = float(load)
        
        # E_out constrained by efficiency factor (0.92)
        # This ensures E_out <= E_in * 0.92, satisfying both energy conservation 
        # and the efficiency < 95% requirement.
        e_out = e_in * efficiency_factor
        
        # Stability index calculation using scipy-compatible exponential decay
        # Using networkx degree centrality as a secondary metric
        centrality = nx.degree_centrality(G)[i % 6]
        metric = np.exp(-0.001 * load) * centrality
        
        results.append((i + 1, load, e_in, e_out, metric))
        
        # Print row
        print(f"{i+1:<6} | {load:<12} | {e_in:<8.2f} | {e_out:<8.2f} | {metric:<12.4f}")

    # Validation logic
    for r in results:
        step, load, e_in, e_out, met = r
        # Energy conservation check
        if e_out > e_in:
            raise ValueError("Energy conservation violated")
        # Efficiency check
        if (e_out / e_in) >= 0.95:
            raise ValueError("Efficiency threshold exceeded")

    print("-" * 65)
    print("Simulation complete. System state verified.")

if __name__ == "__main__":
    run_simulation()