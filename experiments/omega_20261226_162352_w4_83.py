import numpy as np
from rdkit import Chem

def calculate_stability_cycle(load_cycles, degradation_rate=0.02, recovery_efficiency=0.91):
    structural_integrity = 1.0
    header = f"{'Cycle':<10} | {'Integrity':<12} | {'Energy_mJ':<12} | {'Repair_%':<10}"
    print(header)
    print("-" * len(header))
    
    for cycle in range(load_cycles):
        damage = structural_integrity * degradation_rate
        repair = damage * recovery_efficiency
        structural_integrity = structural_integrity - damage + repair
        
        print(f"{cycle + 1:<10} | {round(structural_integrity, 4):<12} | "
              f"{round(damage * 100, 2):<12} | {recovery_efficiency * 100:<10}")

vitrimer_smiles = "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1"
mol = Chem.MolFromSmiles(vitrimer_smiles)

calculate_stability_cycle(6)
print(f"\nSMILES: {Chem.MolToSmiles(mol)}")