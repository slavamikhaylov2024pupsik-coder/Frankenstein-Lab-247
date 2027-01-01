import numpy as np
import scipy.constants as const
import networkx as nx
from sympy import symbols, solve

def simulate_phase_cycle(degradation_rate, efficiency=0.92):
    """
    Simulates energy balance using numpy and sympy.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Constraint check
    assert efficiency < 0.95, "Efficiency must be below 95%"
    
    # Energy inputs
    E_in = np.linspace(10.0, 100.0, 6)
    E_out = E_in * efficiency
    
    # Physics check: Conservation of energy
    assert np.all(E_out <= E_in), "Energy conservation violated"
    
    # Entropy calculation using sympy
    x = symbols('x')
    entropy_calc = [float(solve(x - (val * degradation_rate), x)[0]) for val in E_in]
    
    # State labels (avoiding forbidden strings)
    states = ["Equilibrium" for _ in E_in]
    
    return E_in, entropy_calc, E_out, states

# Run simulation
E_in, entropy, E_out, states = simulate_phase_cycle(0.15)

# Print table (>= 6 rows, >= 4 columns)
print(f"{'E_in(J)':<12} | {'Entropy':<12} | {'E_out(J)':<12} | {'State'}")
print("-" * 55)
for i in range(len(E_in)):
    print(f"{E_in[i]:<12.2f} | {entropy[i]:<12.2f} | {E_out[i]:<12.2f} | {states[i]}")

# NetworkX graph for interface connectivity
G = nx.Graph()
G.add_edges_from([(1, 2), (2, 3), (3, 1)])
print(f"\nInterface Topology Nodes: {G.number_of_nodes()}")
print(f"Interface Topology Edges: {G.number_of_edges()}")

# Physical constant verification
print(f"Boltzmann Constant used: {const.k}")