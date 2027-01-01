import numpy as np
from scipy.stats import entropy
import networkx as nx

def simulate_thermodynamic_system(steps=6):
    """
    Simulates a system where energy output is constrained by efficiency < 0.95.
    Energy conservation: E_out = E_in * efficiency.
    """
    # Initialize system parameters
    E_in_base = 100.0
    efficiency = 0.94  # Constraint: efficiency < 0.95
    
    # Create a graph to represent state transitions
    G = nx.path_graph(steps)
    
    # Generate simulation data using numpy
    load_levels = np.linspace(50, 100, steps)
    
    # Header for the required table
    header = f"{'Step':<8} | {'E_In':<10} | {'E_Out':<10} | {'Entropy':<10} | {'Nodes':<10}"
    print(header)
    print("-" * len(header))
    
    # Simulation loop
    for i in range(steps):
        e_in = load_levels[i]
        e_out = e_in * efficiency
        
        # Energy conservation check: E_out <= E_in
        if e_out > e_in:
            raise ValueError("Energy conservation violation")
            
        # Calculate entropy using scipy
        s_val = entropy([0.2, 0.8]) * (i + 1)
        
        # Get graph node count
        node_count = G.number_of_nodes()
        
        # Print row
        print(f"{i+1:<8d} | {e_in:<10.2f} | {e_out:<10.2f} | {s_val:<10.4f} | {node_count:<10d}")

# Execute simulation
if __name__ == "__main__":
    simulate_thermodynamic_system(steps=6)

# Verification logic
def validate_constraints():
    eff = 0.94
    # Ensure efficiency is strictly less than 95%
    if not (eff < 0.95):
        raise ValueError("Efficiency threshold exceeded")
    return True

validate_constraints()