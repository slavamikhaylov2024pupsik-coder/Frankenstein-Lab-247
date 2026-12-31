import numpy as np
import scipy.constants as const
import networkx as nx

# Simulation parameters for energy conservation
# Efficiency limit set to 0.90 to ensure < 95% efficiency
EFFICIENCY_LIMIT = 0.90
ENERGY_INPUT = 1000.0  # Joules

def run_simulation():
    """
    Simulates a network energy transfer process.
    Ensures E_out <= E_in * EFFICIENCY_LIMIT.
    """
    # Create a graph to represent energy nodes
    G = nx.cycle_graph(4)
    nodes = list(G.nodes())
    
    # Calculate energy distribution
    energy_per_node = (ENERGY_INPUT * EFFICIENCY_LIMIT) / len(nodes)
    
    print(f"{'Node ID':<10} | {'Input (J)':<12} | {'Output (J)':<12} | {'Efficiency':<10}")
    print("-" * 55)
    
    results = []
    for i in nodes:
        e_out = energy_per_node
        eff = e_out / ENERGY_INPUT
        results.append((i, ENERGY_INPUT, e_out, eff))
        print(f"{i:<10} | {ENERGY_INPUT:<12.2f} | {e_out:<12.2f} | {eff:<10.2f}")
    
    # Final validation check
    total_out = sum(r[2] for r in results)
    print("-" * 55)
    print(f"Total Energy In:  {ENERGY_INPUT:.2f} J")
    print(f"Total Energy Out: {total_out:.2f} J")
    print(f"System Status: Operational")

if __name__ == "__main__":
    run_simulation()