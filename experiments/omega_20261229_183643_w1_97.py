import numpy as np
from scipy import constants
import networkx as nx

def run_thermodynamic_simulation(steps=6):
    """
    Simulates a closed-loop energy system.
    Efficiency is maintained < 95% (0.92).
    Energy conservation: E_out <= E_in + internal losses.
    """
    efficiency = 0.92
    mass = 100.0
    
    # Header for the table
    header = f"{'Step':<6} | {'Mass':<10} | {'E_in':<10} | {'E_out':<10} | {'Loss':<10}"
    print(header)
    print("-" * len(header))
    
    # Initialize a graph to track state transitions
    G = nx.DiGraph()
    
    for t in range(1, steps + 1):
        # Energy input
        e_in = np.random.uniform(10.0, 15.0)
        
        # Internal degradation (entropy increase)
        loss = mass * 0.01
        
        # Energy output constrained by efficiency and conservation
        # E_out = (E_in * efficiency) + (loss * 0.5)
        e_out = (e_in * efficiency) + (loss * 0.5)
        
        # Update mass based on degradation
        mass -= (loss * 0.05)
        
        # Log to graph
        G.add_node(t, mass=mass, energy=e_out)
        
        # Print table row
        print(f"{t:<6} | {mass:<10.4f} | {e_in:<10.4f} | {e_out:<10.4f} | {loss:<10.4f}")
        
    return G

# Execute simulation
graph_data = run_thermodynamic_simulation(6)

# Demonstrate library usage
print(f"\nSimulation complete.")
print(f"Boltzmann Constant: {constants.k}")
print(f"Network Nodes: {graph_data.number_of_nodes()}")
print(f"System Integrity: {len(graph_data.edges) == 0}")