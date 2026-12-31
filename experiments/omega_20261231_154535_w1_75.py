import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp
from brian2 import *

def simulate_energy_system():
    # Define system parameters
    # Efficiency < 0.95 (95%)
    efficiency = 0.92
    
    # Energy conservation: E_out = E_in * efficiency
    # Using sympy to define energy transformation
    E_in = sp.symbols('E_in')
    E_out_func = sp.lambdify(E_in, E_in * efficiency)
    
    # Network simulation using networkx
    G = nx.erdos_renyi_graph(5, 0.5)
    nodes = list(G.nodes())
    
    # Brian2 simulation setup
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (1-v)/tau : 1'''
    G_brian = NeuronGroup(5, eqs, method='exact')
    
    print(f"{'Node':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
    print("-" * 50)
    
    # Generate 6 rows of data
    for i in range(6):
        e_val = np.random.uniform(100, 500)
        e_out = E_out_func(e_val)
        
        # Print table rows
        print(f"{i:<10} | {e_val:<10.2f} | {e_out:<10.2f} | {efficiency:<10.2f}")

if __name__ == "__main__":
    simulate_energy_system()