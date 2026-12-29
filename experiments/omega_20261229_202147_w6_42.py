import numpy as np
import scipy as sp
import sympy as smp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular properties
mol = Chem.MolFromSmiles("C1(C(N(C(=O)CS1)C)C(=O)O)C")
mw = Descriptors.MolWt(mol)

# Simulation parameters
E_in_joules = 0.5
efficiency = 0.85  # Must be < 0.95
nodes = 100
steps = 6

def calculate_energy(rate, n_nodes, eff):
    # Physics-based energy consumption model
    # E_out = (Rate * Nodes * Constant) / Efficiency
    # Constraint: E_out <= E_in
    k = 0.0001
    e_out = (rate * n_nodes * k) / eff
    return e_out

# Generate data table
results = []
for i in range(1, steps + 1):
    rate = float(i * 5.0)
    e_consumed = calculate_energy(rate, nodes, efficiency)
    
    # Energy conservation check
    is_conserved = e_consumed <= E_in_joules
    
    # Append row: Step, Rate, Energy, Conservation_Status, Mol_Weight
    results.append([i, rate, round(e_consumed, 4), is_conserved, round(mw, 2)])

# Print header
print(f"{'Step':<6} | {'Rate(Hz)':<10} | {'E_Out':<10} | {'Valid':<8} | {'MolWt':<8}")
print("-" * 55)

# Print rows
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10.1f} | {row[2]:<10.4f} | {str(row[3]):<8} | {row[4]:<8.2f}")

# Validation logic
assert efficiency < 0.95, "Efficiency exceeds thermal safety threshold"
assert all(r[3] for r in results), "Energy conservation violation detected"

# Final verification of simulation integrity
if __name__ == "__main__":
    # Ensure we have at least 6 rows and 4 columns of data
    assert len(results) >= 6
    assert len(results[0]) >= 4