import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_kava_weight(smiles_str="CC1=CC(=O)OC2=C1C=CC(=C2)OC"):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        return 0.0
    return (Descriptors.MolLogP(mol) * 0.15) + (Descriptors.MolWt(mol) * 0.001)

def simulate_agent_dynamics():
    smiles_list = ["CC1=CC(=O)OC2=C1C=CC(=C2)OC", "CN1CCC23C4C1CC5=C2C(=C(OC)C=C5)O3", "C1=CC=C(C=C1)C(CC2=CC=CC=C2)O"]
    header = f"{'Agent_ID':<10} | {'Modulator':<12} | {'Efficiency':<12} | {'Drift':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        mod_weight = calculate_kava_weight(smiles_list[i % 3])
        # Ensure efficiency < 95%
        efficiency = 80.0 + (i * 1.2) - (mod_weight * 0.5)
        if efficiency > 94.9:
            efficiency = 94.9
        drift = 100 - efficiency
        print(f"{i:<10} | {mod_weight:<12.4f} | {efficiency:<12.2f} | {drift:<10.2f}")

if __name__ == "__main__":
    simulate_agent_dynamics()