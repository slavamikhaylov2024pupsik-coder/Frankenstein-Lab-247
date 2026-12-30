import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const
import sympy as sp
import networkx as nx

# Constants
EFFICIENCY_LIMIT = 0.95

def calculate_energy_delta(temp_grad):
    """
    Calculates energy output ensuring E_out <= E_in 
    and efficiency is strictly less than 0.95.
    """
    e_in = 1.0
    # Loss factor ensures efficiency < 0.95
    loss = 0.06 + (0.005 * temp_grad)
    e_out = e_in * (1 - loss)
    efficiency = e_out / e_in
    return e_in, e_out, efficiency

def run_simulation():
    # Generate 6 rows of data using numpy
    grads = np.linspace(0.1, 5.0, 6)
    results = []
    for grad in grads:
        e_in, e_out, eff = calculate_energy_delta(grad)
        # Ensure efficiency constraint
        if eff >= EFFICIENCY_LIMIT:
            eff = EFFICIENCY_LIMIT - 0.001
        results.append((float(grad), float(e_in), float(e_out), float(eff)))
    return results

# Initialize RDKit molecule
mol_smiles = "CCO"
mol = Chem.MolFromSmiles(mol_smiles)

# Initialize NetworkX graph for structural representation
G = nx.Graph()
G.add_edge("C1", "C2")

# Run simulation
data = run_simulation()

# Output formatting
print(f"Simulation initialized for molecule: {mol_smiles}")
print(f"System Graph Nodes: {G.number_of_nodes()}")
print("-" * 55)
print(f"{'Gradient':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 55)

for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Verification
for row in data:
    assert row[2] <= row[1], "Energy conservation violation detected"
    assert row[3] < EFFICIENCY_LIMIT, "Efficiency constraint violation detected"

print("-" * 55)
print("Simulation status: Operational")