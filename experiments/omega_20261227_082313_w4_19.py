import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for AMMR Cycle Efficiency
def calculate_stability_cycle(cycles, decay_rate):
    base_eff = 0.98
    efficiency_log = []
    for i in range(cycles):
        if i % 10 == 0:
            base_eff = 0.94 
        else:
            base_eff -= decay_rate
        efficiency_log.append(max(base_eff, 0.70))
    return efficiency_log

cycles = np.arange(1, 13)
efficiencies = calculate_stability_cycle(12, 0.02)

phase_shift = np.round(2.2 * np.exp(-0.01 * cycles), 3)
degradation = np.round(0.5 + 0.05 * cycles, 2)
eff_pct = [round(e * 100, 2) for e in efficiencies]

# Print table
header = f"{'Cycle':<8} | {'Phase (rad)':<12} | {'Degradation (nm)':<18} | {'Efficiency (%)':<15}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<8} | {phase_shift[i]:<12} | {degradation[i]:<18} | {eff_pct[i]:<15}")

# SMILES for the catalytic degradation site
smiles_site = "C[C@H](c1ccccc1)C(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(smiles_site)
print(f"\nTarget Reactive Site SMILES: {smiles_site}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} g/mol")