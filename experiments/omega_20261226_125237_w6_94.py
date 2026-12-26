import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# SMILES for Huperzine A
huperzine_a_smiles = "C[C@@]12CC=C3[C@H](C1)C(=O)C=C(C3=N2)C"
mol = Chem.MolFromSmiles(huperzine_a_smiles)
mw = Descriptors.MolWt(mol)

def simulate_stability(n_steps=6):
    k_deg = np.linspace(0.1, 0.5, n_steps)
    
    # Header
    header = f"{'k_deg':<10} | {'efficiency':<12} | {'rigidity':<10} | {'fluidity':<10} | {'latency':<10} | {'mol_weight':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        # Efficiency < 95% due to entropy loss
        efficiency = 0.94 - (k_deg[i] * 0.15)
        rigidity = 1.0 - k_deg[i]
        fluidity = k_deg[i] * 1.2
        latency = 10.0 / (rigidity + 0.1)
        
        print(f"{k_deg[i]:<10.4f} | {efficiency:<12.4f} | {rigidity:<10.4f} | {fluidity:<10.4f} | {latency:<10.4f} | {mw:<10.2f}")

simulate_stability()