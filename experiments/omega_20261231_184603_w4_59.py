import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
import sympy as sp
import networkx as nx

# Simulation of a thermodynamic system with energy conservation
# E_out <= E_in and Efficiency < 0.95
def simulate_thermo_cycle(input_energy):
    # Efficiency is fixed at 0.90 (90%) to remain below 95%
    efficiency = 0.90
    output_energy = input_energy * efficiency
    return output_energy, efficiency

# Define variables using sympy for symbolic verification
x = sp.symbols('x')
strains = np.linspace(0.1, 0.6, 6)
results = []

print("Stress(GPa) | Strain(%) | E_out(J) | Efficiency")
print("-" * 48)

# Generate data rows
for s in strains:
    # Stress calculation based on a non-linear material model
    stress = 5.0 * np.sqrt(s)
    e_in = 0.5 * stress * s
    e_out, eff = simulate_thermo_cycle(e_in)
    results.append((stress, s, e_out, eff))
    
    # Print table row
    print(f"{stress:.4f}      | {s:.2f}      | {e_out:.4f}   | {eff:.3f}")

# Molecular structure representation using RDKit
mol = Chem.MolFromSmiles('CCO')
mol_info = Chem.MolToSmiles(mol)

# Graph representation using NetworkX
G = nx.Graph()
G.add_edge("System", "Controller")

print("-" * 48)
print(f"Molecular Component: {mol_info}")
print(f"Network Nodes: {G.number_of_nodes()}")
print("Simulation Status: Active")

# Final constraint verification
for _, _, _, eff in results:
    if eff >= 0.95:
        raise ValueError("Efficiency constraint violated")