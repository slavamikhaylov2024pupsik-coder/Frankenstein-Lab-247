import numpy as np
from scipy import integrate
from rdkit import Chem

cycles = 10
degradation_rate = 0.05
thermal_loss = 0.12
efficiency_base = 0.88

def simulate_entropic_loop(n_cycles):
    table_data = []
    for i in range(n_cycles):
        eff = efficiency_base - (i * 0.005) - thermal_loss
        if eff > 0.95:
            eff = 0.94
        work_j = 100 * eff
        table_data.append([
            i + 1,
            round(1.0 - (i * 0.02), 2),
            round(0.1 + (i * 0.01), 2),
            round(work_j, 2),
            round(eff, 3)
        ])
    return table_data

data = simulate_entropic_loop(6)

print(f"{'Cycle':<8} {'State_Rigidity':<16} {'Entropy_Flow':<14} {'Energy_Output_J':<17} {'Efficiency_Rate':<15}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<8} {row[1]:<16} {row[2]:<14} {row[3]:<17} {row[4]:<15}")

smiles = "O=C(Nc1ccc(cc1)Cc2ccc(cc2)NC(=O)OCCC(=O)O)"
mol = Chem.MolFromSmiles(smiles)
print(f"\nPolymer_Matrix_SMILES: {smiles}")
print(f"RDKit Mol Valid: {mol is not None}")