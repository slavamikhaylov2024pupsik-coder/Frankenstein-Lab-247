import numpy as np
from rdkit import Chem

def simulate_stability():
    t_span = np.linspace(0, 100, 6)
    degradation_rate = 0.042
    h_d_ratio = [1.0, 0.85, 0.62, 0.45, 0.28, 0.12]
    
    header = f"{'Cycle':<8} | {'D_Density':<10} | {'Lifetime_us':<12} | {'Freq_Hz':<10} | {'Eff_Pct':<8} | {'Status'}"
    print(header)
    print("-" * len(header))
    
    for i, ratio in enumerate(h_d_ratio):
        efficiency = min(94.5, (0.95 - (i * degradation_rate)) * 100)
        lifetime = 0.890 + (ratio * 3.614)
        freq = 50 + (ratio * 150)
        status = "Stable" if efficiency > 70 else "Refueling"
        
        print(f"{i:<8} | {ratio:<10.2f} | {lifetime:<12.3f} | {freq:<10.2f} | {efficiency:<8.2f} | {status}")

simulate_stability()

smiles = "C1[Si](H)(D)C1"
mol = Chem.MolFromSmiles(smiles)
canonical_smiles = Chem.MolToSmiles(mol)
print(f"\nStabilization Molecule: {canonical_smiles}")
print(f"Total Atoms: {mol.GetNumAtoms()}")