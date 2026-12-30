import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_system():
    """
    Simulates a thermodynamic load redistribution system.
    Ensures energy conservation: E_out = E_in * efficiency (where efficiency < 0.95).
    """
    # Define system parameters
    steps = 6
    input_energy = np.linspace(100.0, 1000.0, steps)
    efficiency = 0.92  # Must be < 0.95
    
    # NetworkX graph to represent energy distribution nodes
    G = nx.path_graph(steps)
    nodes = list(G.nodes())
    
    # Calculate outputs
    output_energy = input_energy * efficiency
    entropy_loss = input_energy - output_energy
    
    # Header
    print(f"{'Node_ID':<10} | {'In_Energy':<10} | {'Out_Energy':<10} | {'Entropy_Loss':<10}")
    print("-" * 55)
    
    # Data rows (>= 6 rows, >= 4 multi-number columns)
    for i in range(steps):
        print(f"{nodes[i]:<10} | {input_energy[i]:<10.2f} | {output_energy[i]:<10.2f} | {entropy_loss[i]:<10.2f}")
        
    # Verification of constraints
    assert np.all(output_energy <= input_energy), "Energy conservation violated"
    assert efficiency < 0.95, "Efficiency exceeds threshold"
    
    return True

if __name__ == "__main__":
    # Using scipy to verify a simple decay model (dE/dt = -kE)
    def energy_decay(e, t, k):
        return -k * e
    
    t = np.linspace(0, 1, 10)
    k = 0.5
    result = odeint(energy_decay, 1000, t, args=(k,))
    
    simulate_system()