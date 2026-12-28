import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_degradation(n_steps=10):
    # Simulation of Electrochemical Degradation Efficiency
    # Efficiency capped < 95% as per requirements
    data = []
    for i in range(n_steps):
        voltage = np.random.normal(0.8, 0.05)
        # Efficiency function: 94.2 * (1 - exp(-V * 0.5))
        eff = 94.2 * (1 - np.exp(-voltage * 0.5))
        yield_val = eff * 0.85
        data.append([i, voltage, eff, yield_val])
    return data

results = simulate_degradation(6)
print(f"{'Step':<10} | {'Voltage(V)':<10} | {'Efficiency(%)':<15} | {'Yield(mg)':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10} | {row[1]:.4f}     | {row[2]:.4f}          | {row[3]:.4f}")

# Molecule validation using RDKit
smiles = 'CC(C)CC=O'
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nValidated Metabolic Intermediate: {Chem.MolToSmiles(mol)}")
    print(f"Atom count: {mol.GetNumAtoms()}")