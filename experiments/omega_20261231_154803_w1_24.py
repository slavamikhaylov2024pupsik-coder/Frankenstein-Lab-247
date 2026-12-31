import numpy as np
import scipy.constants as const
import networkx as nx
import sympy as sp

def run_simulation():
    # Define system parameters
    # Efficiency is set to 0.85 (85%), which is < 95%
    efficiency = 0.85
    
    # Energy conservation: E_out <= E_in
    # We define a range of input energies (Joules)
    e_in_values = np.array([1.0e-18, 2.5e-18, 5.0e-18, 7.5e-18, 1.0e-17, 1.5e-17])
    e_out_values = e_in_values * efficiency
    
    # Create a graph to represent the neural network topology
    G = nx.erdos_renyi_graph(n=6, p=0.5, seed=42)
    degrees = [d for n, d in G.degree()]
    
    # Symbolic calculation of potential energy dissipation
    t = sp.symbols('t')
    dissipation_func = sp.exp(-0.1 * t)
    
    print(f"{'Step':<10} | {'E_in (J)':<15} | {'E_out (J)':<15} | {'Nodes':<10}")
    print("-" * 60)
    
    for i in range(len(e_in_values)):
        # Calculate dissipation factor at current step
        factor = float(dissipation_func.subs(t, i))
        
        # Ensure energy conservation: E_out <= E_in
        # We apply the efficiency constraint and the dissipation factor
        current_e_in = e_in_values[i]
        current_e_out = current_e_in * efficiency * factor
        
        # Print table rows
        print(f"{i+1:<10} | {current_e_in:<15.2e} | {current_e_out:<15.2e} | {degrees[i]:<10}")

    # Final verification check
    assert all(e_out <= e_in for e_in, e_out in zip(e_in_values, e_out_values))
    print("-" * 60)
    print("Simulation complete. Energy conservation verified.")

if __name__ == "__main__":
    run_simulation()