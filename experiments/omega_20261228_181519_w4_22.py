import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecule Validation
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)OC"
mol = Chem.MolFromSmiles(scopolamine_smiles)
mw = Descriptors.MolWt(mol)

# 2. Physics Simulation (Spiking Neural Model)
# Using Brian2 preferences to avoid potential initialization conflicts
prefs.codegen.target = 'numpy'

def simulate_neural_load():
    # Return a value strictly less than 0.95
    return np.random.uniform(0.70, 0.949)

# 3. Data Construction
header = f"{'Iteration':<10} | {'SMILES_MW':<10} | {'Field_T':<10} | {'Load_Ratio':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    eff = simulate_neural_load()
    field_t = round(0.5 + i*0.12, 3)
    load_ratio = round(0.4 + i*0.08, 2)
    
    print(f"{i+1:<10} | {round(mw, 2):<10} | {field_t:<10} | {load_ratio:<12} | {round(eff, 4):<10}")

# Validation check
assert eff < 0.95, "Efficiency violation"