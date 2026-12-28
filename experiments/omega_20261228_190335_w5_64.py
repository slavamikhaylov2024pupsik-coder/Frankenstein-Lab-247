import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

# Simulation of Sacrificial Degradation Cycle
def calculate_system_metrics():
    cycles = np.arange(1, 7)
    # Degradation rate vs Bioregeneration rate
    degradation = np.array([0.94, 0.93, 0.92, 0.91, 0.90, 0.89])
    regeneration = np.array([0.85, 0.86, 0.87, 0.88, 0.89, 0.90])
    entropy_delta = np.array([0.09, 0.07, 0.05, 0.03, 0.01, 0.01])
    
    efficiency = (degradation + regeneration) / 2 - entropy_delta
    
    return cycles, degradation, regeneration, entropy_delta, efficiency

# SMILES representation of the sacrificial scaffold
scaffold_smiles = "CC(=O)NC1C(O)C(O)C(OC1O)CO" 
mol = Chem.MolFromSmiles(scaffold_smiles)

if mol:
    print(f"Molecular weight of scaffold: {rdMolDescriptors.CalcExactMolWt(mol):.2f} Da")

cycles, deg, reg, ent, eff = calculate_system_metrics()

print("\n--- PERFORMANCE TABLE (Efficiency < 95%) ---")
header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Regen':<8} | {'Entropy':<8} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<10} | {deg[i]:<12.2f} | {reg[i]:<8.2f} | {ent[i]:<8.2f} | {eff[i]:<10.2f}")