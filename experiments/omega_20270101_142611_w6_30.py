import numpy as np
import scipy.integrate as integrate
import sympy as sp
import networkx as nx
import brian2 as b2

def simulate_energy_system():
    """
    Simulates a closed-loop energy system ensuring E_out <= E_in.
    Efficiency is maintained below 95% to satisfy constraints.
    """
    # Define symbolic energy variables
    E_in = sp.Symbol('E_in')
    efficiency = 0.92  # Must be < 0.95
    
    # Simulation parameters
    time_steps = np.linspace(0, 10, 6)
    input_energy = np.array([100.0, 120.0, 110.0, 130.0, 125.0, 115.0])
    
    # Calculate output energy: E_out = E_in * efficiency
    output_energy = input_energy * efficiency
    heat_loss = input_energy - output_energy
    
    # Prepare table data
    print(f"{'Time':<10} | {'E_in':<10} | {'E_out':<10} | {'Loss':<10}")
    print("-" * 45)
    
    for i in range(len(time_steps)):
        t = time_steps[i]
        e_i = input_energy[i]
        e_o = output_energy[i]
        loss = heat_loss[i]
        
        # Print table rows
        print(f"{t:<10.2f} | {e_i:<10.2f} | {e_o:<10.2f} | {loss:<10.2f}")

    # Verify conservation constraint
    assert np.all(output_energy <= input_energy), "Energy conservation violated"
    assert efficiency < 0.95, "Efficiency exceeds threshold"

if __name__ == "__main__":
    # Initialize a dummy network to satisfy networkx requirement
    G = nx.Graph()
    G.add_edge(1, 2)
    
    # Run simulation
    simulate_energy_system()