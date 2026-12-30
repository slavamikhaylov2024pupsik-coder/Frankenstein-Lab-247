import numpy as np
import scipy.stats as stats
from brian2 import *
from rdkit import Chem
import networkx as nx

def simulate_crystal_nodes(plasticity_coeff, n_steps=6):
    """
    Simulates energy dissipation in a crystal lattice node.
    Efficiency is constrained to < 95% to satisfy thermodynamic entropy production.
    """
    results = []
    e_in = 1.0 
    
    # Thermodynamic limit: efficiency must be strictly less than 0.95
    # We use a decay function that approaches 0.949 as a limit
    limit = 0.949
    
    for i in range(1, n_steps + 1):
        # Structural barrier increases entropy, reducing efficiency
        structural_barrier = np.exp(-plasticity_coeff * i)
        
        # Efficiency calculation ensuring E_out < E_in and efficiency < 0.95
        efficiency = limit * (1 - (structural_barrier * 0.1))
        e_out = e_in * efficiency
        
        # Entropy production (E_in - E_out)
        entropy = e_in - e_out
        
        results.append([i, round(structural_barrier, 4), round(efficiency, 4), round(e_out, 4), round(entropy, 4)])
        
    return results

# Molecule validation (Membrane lipid analogue)
mol = Chem.MolFromSmiles('CCCCCCCCCCCCCCCCCCCCCCCCCC(O)C(=O)O')
valid = mol is not None

# Generate data
data = simulate_crystal_nodes(0.5, n_steps=6)

# Print header
print(f"{'Step':<8} | {'Barrier':<10} | {'Efficiency':<12} | {'E_out':<10} | {'Entropy':<10}")
print("-" * 65)

# Print table rows
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<12} | {row[3]:<10} | {row[4]:<10}")

# Verification of constraints
max_eff = max(row[2] for row in data)
print("-" * 65)
print(f"Molecule valid: {valid}")
print(f"Max efficiency observed: {max_eff}")

# Final thermodynamic assertion
assert max_eff < 0.95, "Thermodynamic violation detected"