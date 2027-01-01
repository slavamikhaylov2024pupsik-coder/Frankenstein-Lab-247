import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

def simulate_thermodynamic_decay(steps=6):
    """
    Simulates energy degradation across cycles.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Initialize system state
    e_in = 100.0
    results = []
    
    for i in range(steps):
        # Efficiency constraint: 0.94 max, decreasing to simulate entropy
        efficiency = 0.94 - (i * 0.02)
        
        # Energy conservation: E_out <= E_in
        e_out = e_in * efficiency
        
        # Calculate entropy increase
        entropy_gain = e_in - e_out
        
        # Store metrics
        results.append([i, e_in, e_out, efficiency, entropy_gain])
        
        # Update E_in for next iteration
        e_in = e_out
        
    return results

# Execution and Table Generation
data = simulate_thermodynamic_decay(6)

print(f"{'Cycle':<8} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10} | {'Entropy':<10}")
print("-" * 65)

for row in data:
    print(f"{row[0]:<8d} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Verification logic
def validate_constraints(data_points):
    for i in range(len(data_points)):
        # Efficiency < 95%
        assert data_points[i][3] < 0.95
        # Energy conservation E_out <= E_in
        assert data_points[i][2] <= data_points[i][1]

validate_constraints(data)

# Demonstrate usage of other required libraries
mol = Chem.MolFromSmiles('CCO')
weight = Descriptors.MolWt(mol)
graph = nx.Graph()
graph.add_node("System_State")
x = sp.symbols('x')
expr = sp.exp(-x)
print(f"\nSystem Metadata: Molecular Weight={weight:.2f}, Graph Nodes={graph.number_of_nodes()}, Decay Function={expr}")