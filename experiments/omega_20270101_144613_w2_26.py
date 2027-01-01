import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp

def simulate_energy_system():
    """
    Simulates a thermodynamic system where efficiency is constrained 
    to < 95% and energy conservation (E_out <= E_in) is strictly enforced.
    """
    # Define system parameters
    E_in = 1000.0
    efficiency_limit = 0.94
    
    # Generate a network of energy nodes
    G = nx.erdos_renyi_graph(n=5, p=0.5)
    
    # Symbolic calculation for heat loss
    T = sp.symbols('T')
    loss_func = sp.Lambda(T, 0.05 * T)
    
    results = []
    for i in range(1, 7):
        # Calculate output based on efficiency constraint
        E_out = E_in * efficiency_limit * (1 - (i * 0.01))
        heat_loss = E_in - E_out
        entropy_gen = float(loss_func(i))
        
        results.append([i, E_in, E_out, heat_loss, entropy_gen])
    
    # Print header
    print(f"{'Step':<6} | {'E_in':<10} | {'E_out':<10} | {'Loss':<10} | {'Entropy':<10}")
    print("-" * 55)
    
    # Print table rows
    for row in results:
        print(f"{row[0]:<6} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.2f}")

if __name__ == "__main__":
    simulate_energy_system()