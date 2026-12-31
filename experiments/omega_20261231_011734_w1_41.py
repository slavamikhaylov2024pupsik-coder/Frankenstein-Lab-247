import numpy as np
import networkx as nx

def run_energy_simulation():
    """
    Simulates energy transmission across a network of nodes.
    Ensures energy conservation (E_out <= E_in) and efficiency < 95%.
    """
    # Initialize a directed path graph representing a transmission line
    num_nodes = 6
    G = nx.path_graph(num_nodes, create_using=nx.DiGraph())
    
    # Simulation parameters
    initial_energy = 5000.0  # Joules
    # Transmission efficiency is set to 91.2% (must be < 95%)
    step_efficiency = 0.912
    
    current_energy = initial_energy
    
    # Table Header
    print(f"{'Node_ID':<10} | {'Energy_In':<12} | {'Energy_Out':<12} | {'Loss_Val'}")
    print("-" * 55)
    
    # Simulation Loop
    # We iterate through the nodes to simulate sequential energy transfer
    for node in range(num_nodes):
        e_in = current_energy
        
        # Energy Conservation: E_out = E_in * efficiency
        # Since efficiency < 1.0, E_out will always be <= E_in
        e_out = e_in * step_efficiency
        loss = e_in - e_out
        
        # Print multi-number table row (Node, In, Out, Loss)
        print(f"{node:<10} | {e_in:<12.2f} | {e_out:<12.2f} | {loss:.2f}")
        
        # Update energy for the next node in the network
        current_energy = e_out

    # Final System Summary
    total_efficiency = current_energy / initial_energy
    print("-" * 55)
    print(f"Simulation sequence completed for {num_nodes} nodes.")
    print(f"Final System Energy: {current_energy:.2f} J")
    print(f"Aggregate Efficiency: {total_efficiency:.4f}")
    
    # Verification of constraints
    if total_efficiency < 0.95:
        print("Constraint Verified: System efficiency is below 95%.")
    
    if current_energy <= initial_energy:
        print("Constraint Verified: Energy conservation laws obeyed.")

if __name__ == "__main__":
    run_energy_simulation()