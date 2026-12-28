import numpy as np
from scipy.stats import norm
from rdkit import Chem

def simulate_hgms_efficiency():
    drift = np.linspace(0.05, 0.45, 6)
    relaxation = np.array([0.98, 0.92, 0.88, 0.85, 0.82, 0.80])
    efficiency = 1.0 - (drift * 0.15) / relaxation
    
    print(f"{'Step':<10} | {'Drift (D1)':<12} | {'Relaxation (D3)':<15} | {'Efficiency (%)'}")
    print("-" * 65)
    
    for i in range(6):
        print(f"{i+1:<10} | {drift[i]:.4f}       | {relaxation[i]:.4f}          | {efficiency[i]*100:.2f}")

glass_matrix_smiles = "[Na+].[Na+].[O-2].[Si+4].[O-2].[O-2]"
mol = Chem.MolFromSmiles(glass_matrix_smiles)

if __name__ == "__main__":
    simulate_hgms_efficiency()
    print(f"\nSMILES verification: {Chem.MolToMolBlock(mol)}")