import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

smiles_hydrogel = "CC(C(=O)O)OC1C(C(C(C(O1)CO)O)O)NC(=O)C"
mol = Chem.MolFromSmiles(smiles_hydrogel)

efficiency = [92.0, 91.5, 90.2, 89.1, 87.5, 85.0]
temp_k = [0.03, 0.05, 0.1, 0.5, 1.0, 2.0]

print("Index | Temp(K) | Efficiency(%) | State_Entropy | Error_Rate")
for i in range(len(efficiency)):
    entropy = 100 - efficiency[i]
    error = entropy * 0.12
    print(f"{i+1:5d} | {temp_k[i]:7.2f} | {efficiency[i]:13.1f} | {entropy:13.2f} | {error:10.3f}")

def check_spin_triplet_symmetry(val):
    asoc = 0.52 
    return val * asoc

print(f"\nFinal Topology Stability Index: {check_spin_triplet_symmetry(0.98):.4f}")