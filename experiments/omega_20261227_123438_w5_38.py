import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_nko_efficiency():
    jj_count = 363168
    time_steps = np.arange(10, 70, 10)
    
    print(f"{'Time_ms':<10} | {'JJ_Nodes':<10} | {'Eff_%':<8} | {'Power_mW':<10} | {'State':<8} | {'Entropy'}")
    print("-" * 70)
    
    for t in time_steps:
        lambda_decay = 0.0012
        efficiency = 93.5 * np.exp(-lambda_decay * t)
        power_mw = (jj_count * 1e-12) / (1 + (t * 0.05))
        state = "Rigid" if t < 30 else "Fluid"
        entropy = t * 0.42
        
        print(f"{t:<10} | {jj_count:<10} | {efficiency:<8.2f} | {power_mw:<10.4f} | {state:<8} | {entropy:.2f}")

calculate_nko_efficiency()

smiles_ligand = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_ligand)
print(f"\nInterface Stabilizer SMILES: {smiles_ligand}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")