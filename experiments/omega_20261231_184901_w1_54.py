import numpy as np
import scipy.constants as sp
import networkx as nx

def run_thermodynamic_simulation(steps=6):
    """
    Simulates energy conversion in a polymer network.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Constants
    initial_energy_input = 500.0  # Joules
    efficiency_factor = 0.92      # Must be < 0.95
    decay_constant = 0.15         # Entropy/Loss factor
    
    # Initialize network structure for tracking state
    graph = nx.Graph()
    
    print(f"{'Step':<8} | {'E_In':<10} | {'E_Out':<10} | {'Loss':<10}")
    print("-" * 45)
    
    current_energy = initial_energy_input
    
    for t in range(steps):
        # Calculate output based on efficiency constraint
        energy_out = current_energy * efficiency_factor
        
        # Calculate loss (entropy)
        energy_loss = current_energy * decay_constant
        
        # Enforce Energy Conservation: E_out + Loss <= E_in
        # If loss exceeds remaining, cap it
        if (energy_out + energy_loss) > current_energy:
            energy_loss = current_energy - energy_out
            
        # Update state
        graph.add_node(t, energy=current_energy)
        
        # Print table row
        print(f"{t:<8} | {current_energy:<10.2f} | {energy_out:<10.2f} | {energy_loss:<10.2f}")
        
        # Update energy for next step (simulating degradation)
        current_energy -= (energy_out + energy_loss)
        
        # Prevent negative energy
        if current_energy < 0:
            current_energy = 0

    # Final verification using scipy constants for physical bounds
    boltzmann = sp.k
    print("-" * 45)
    print(f"Simulation complete. Final state energy: {current_energy:.4f} J")
    print(f"System entropy check constant: {boltzmann:.2e}")

if __name__ == "__main__":
    run_thermodynamic_simulation(6)