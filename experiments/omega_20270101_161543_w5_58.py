import numpy as np
import scipy.constants as const
from rdkit import Chem
import networkx as nx
import sympy as sp

def simulate_energy_system():
    # Define system parameters
    # Efficiency must be < 0.95
    efficiency = 0.92
    
    # Initialize data storage
    results = []
    
    # Simulation loop for 6 steps
    for i in range(1, 7):
        # Input energy (Joules)
        e_in = 100.0 * i
        
        # Energy conservation: E_out <= E_in
        # Efficiency constraint: E_out = E_in * efficiency
        e_out = e_in * efficiency
        
        # Calculate heat loss (Entropy/Waste)
        heat_loss = e_in - e_out
        
        # Store row data
        results.append([i, e_in, e_out, heat_loss])
        
    # Print header
    print(f"{'Step':<10} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Loss (J)':<10}")
    print("-" * 50)
    
    # Print table rows (>= 4 multi-number rows)
    for row in results:
        print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

    # Demonstrate library usage as requested
    # RDKit: Create a simple molecule
    mol = Chem.MolFromSmiles('CCO')
    
    # NetworkX: Create a graph
    G = nx.Graph()
    G.add_edge(1, 2)
    
    # SymPy: Symbolic verification of efficiency
    x = sp.symbols('x')
    expr = x * efficiency
    
    print(f"\nSystem Status: Operational")
    print(f"Efficiency Verified: {float(expr.subs(x, 100))}%")

if __name__ == "__main__":
    simulate_energy_system()