import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_system_simulation():
    headers = ["Cycle_ID", "Degradation_Rate", "Efficiency_Percent", "Stability_Index", "Entropy_J_K", "Phase_State"]
    data = []
    for cycle in range(6):
        degradation_rate = 0.05 + (0.01 * cycle)
        efficiency = 94.2 - (0.5 * cycle)
        stability = 88.0 + (1.2 * cycle)
        entropy = 12.5 + (2.1 * cycle)
        
        data.append([
            str(cycle + 1),
            f"{round(degradation_rate, 4):.4f}",
            f"{round(efficiency, 2):.2f}",
            f"{round(stability, 2):.2f}",
            f"{round(entropy, 2):.2f}",
            "Solid-Fluid"
        ])
    
    col_widths = [max(len(h), max(len(row[i]) for row in data)) for i, h in enumerate(headers)]
    
    header_row = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    separator = "-+-".join("-" * col_widths[i] for i in range(len(headers)))
    
    print(header_row)
    print(separator)
    for row in data:
        print(" | ".join(row[i].ljust(col_widths[i]) for i in range(len(row))))

if __name__ == "__main__":
    print("--- PARACONSISTENT_FUSION DYNAMICS TABLE ---")
    run_system_simulation()

    smiles_str = "C1=CC=C(C=C1)NC2=CC=C(C=C2)N"
    mol = Chem.MolFromSmiles(smiles_str)
    mw = Descriptors.ExactMolWt(mol)
    print(f"\nMolecular Scaffold (SMILES): {smiles_str} (MW: {mw:.2f})")