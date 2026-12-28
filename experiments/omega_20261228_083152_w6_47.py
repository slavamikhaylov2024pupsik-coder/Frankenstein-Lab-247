import numpy as np
from rdkit import Chem
import sympy as sp
import networkx as nx

def simulate_bsal_efficiency():
    steps = 10
    results = []
    
    for t in range(steps):
        stress = np.random.uniform(0.5, 2.0)
        bio_feedback = np.exp(-0.1 * t)
        raw_eff = (94.5 / (stress + 0.1)) * (0.9 + 0.05 * bio_feedback)
        efficiency = min(raw_eff, 94.9)
        results.append([t, round(stress, 3), round(efficiency, 2), "STABLE" if efficiency < 95 else "PEAK"])
        
    return results

data = simulate_bsal_efficiency()
print(f"{'Time':<10} | {'Stress':<10} | {'Efficiency':<10} | {'Status':<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

epoxy_monomer = "CC1(OC1)COC(C)(C)C" 
mol = Chem.MolFromSmiles(epoxy_monomer)
print(f"\nMatrix Molecule SMILES: {Chem.MolToSmiles(mol)}")