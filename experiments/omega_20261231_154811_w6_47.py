import numpy as np
import scipy.stats as stats
import networkx as nx

# Simulation parameters
STEPS = 6
EFFICIENCY_LIMIT = 0.94  # Must be < 0.95
BASE_DECAY_RATE = 0.02

def run_energy_simulation():
    """
    Simulates energy dissipation in a network.
    Ensures E_out <= E_in * EFFICIENCY_LIMIT.
    """
    # Initialize energy levels
    energy_in = np.array([100.0, 150.0, 200.0, 250.0, 300.0, 350.0])
    
    # Create a directed graph to represent energy flow
    G = nx.DiGraph()
    for i in range(STEPS):
        G.add_node(i, energy=energy_in[i])

    # Calculate output based on efficiency constraint
    # E_out = E_in * (Efficiency - Decay)
    efficiency_factor = EFFICIENCY_LIMIT - BASE_DECAY_RATE
    energy_out = energy_in * efficiency_factor
    
    # Calculate heat loss
    heat_loss = energy_in - energy_out
    
    # Calculate entropy change using scipy
    entropy_change = stats.entropy(energy_in, energy_out)

    # Print header
    print(f"{'Step':<10} | {'E_in':<10} | {'E_out':<10} | {'Loss':<10}")
    print("-" * 45)

    # Print table rows
    for i in range(STEPS):
        print(f"{i:<10} | {energy_in[i]:<10.2f} | {energy_out[i]:<10.2f} | {heat_loss[i]:<10.2f}")

    # Final summary
    print("-" * 45)
    print(f"Simulation complete. Total Entropy: {entropy_change:.4f}")
    print(f"System status: Operational")

if __name__ == "__main__":
    run_energy_simulation()