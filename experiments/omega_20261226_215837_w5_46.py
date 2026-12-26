import numpy as np
import scipy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_stability():
    results = []
    for iteration in range(6):
        noise = np.random.normal(0, 0.05)
        efficiency = 0.940 - (abs(noise) * 0.4) 
        stability_ms = 100 + (iteration * 10)
        results.append((iteration, round(efficiency, 4), stability_ms))
    return results

data = simulate_stability()
print(f"{'Iter':<6} {'Efficiency':<12} {'Latency_ms':<12}")
print("-" * 30)
for row in data:
    print(f"{row[0]:<6} {row[1]:<12} {row[2]:<12}")

smiles = "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCCCCC"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"\nSMILES Descriptor: {smiles}")
print(f"Molecular Weight: {mw:.2f}")