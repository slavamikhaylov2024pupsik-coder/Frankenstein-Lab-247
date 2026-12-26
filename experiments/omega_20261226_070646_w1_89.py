import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_chono_lattice():
    t = np.linspace(0, 100, 7)
    degradation_rate = 0.08 * t
    crystallization_yield = 1.0 - (0.012 * t)
    
    smiles_list = [
        "CCCCCCCC",
        "CC(O)CC(O)CC",
        "CC(O)C[C@H]1O[C@H]1C",
        "C1=CC=CC=C1[Zn]C",
        "O=C([O-])[O-]",
        "C1=CC=CC=C1",
        "C"
    ]
    
    header = f"{'Time':<10} | {'Entropy':<10} | {'Eff %':<10} | {'MolWt':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(t)):
        mol = Chem.MolFromSmiles(smiles_list[i])
        mw = Descriptors.MolWt(mol) if mol else 0
        eff = max(0, crystallization_yield[i] * 100)
        
        print(f"{t[i]:<10.1f} | {degradation_rate[i]:<10.3f} | {eff:<10.2f} | {mw:<10.2f}")

if __name__ == "__main__":
    simulate_chono_lattice()