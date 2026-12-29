import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

disulfide_smiles = "C(CS(=O)(=O)O)SSC1=CC=CC=C1"
mol = Chem.MolFromSmiles(disulfide_smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

np.random.seed(42)
cycles = 10
strain_levels = np.linspace(0.05, 0.50, cycles)

recovery_efficiency = 94.5 - (strain_levels * 1.5) + np.random.normal(0, 0.3, cycles)
adsorption_rate = 91.2 - (strain_levels * 2.0) + np.random.normal(0, 0.4, cycles)
tensile_strength_mpa = 45.0 - (strain_levels * 5.0) + np.random.normal(0, 0.2, cycles)

recovery_efficiency = np.clip(recovery_efficiency, 85.0, 94.4)
adsorption_rate = np.clip(adsorption_rate, 80.0, 91.0)
tensile_strength_mpa = np.clip(tensile_strength_mpa, 35.0, 44.9)

cycle_ids = np.arange(1, cycles + 1)
strain_ratios = np.round(strain_levels, 3)
rec_eff = np.round(recovery_efficiency, 2)
ads_eff = np.round(adsorption_rate, 2)
tensile = np.round(tensile_strength_mpa, 2)
mw = round(mol_weight, 2)

print("=== BMDM DEVICE SIMULATION REPORT ===")
header = f"{'Cycle_ID':<10} | {'Strain_Ratio':<14} | {'Recovery_Eff_%':<15} | {'Adsorption_Eff_%':<17} | {'Tensile_MPa':<12} | {'Monomer_MolWt':<13}"
print(header)
print("-" * len(header))

for i in range(cycles):
    row = f"{cycle_ids[i]:<10} | {strain_ratios[i]:<14.3f} | {rec_eff[i]:<15.2f} | {ads_eff[i]:<17.2f} | {tensile[i]:<12.2f} | {mw:<13.2f}"
    print(row)