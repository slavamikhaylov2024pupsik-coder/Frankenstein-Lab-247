import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

smiles_fragment = "C(C(C(=O)O)(F)F)(F)(F)O"
mol = Chem.MolFromSmiles(smiles_fragment)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

print("--- RDKit Молекулярный Анализ ---")
print(f"SMILES: {smiles_fragment}")
print(f"Молекулярная масса: {mol_weight:.2f} Да")
print(f"LogP: {logp:.2f}")
print(f"TPSA: {tpsa:.2f} Å²")

light_intensity = np.linspace(100.0, 1000.0, 6)
efficiency = 0.85
e_in_list = light_intensity * 1.5
e_out_list = e_in_list * efficiency
degradation_rate = e_out_list * 0.002
co2_released = degradation_rate * 2.5

print("\n--- Таблица энергобаланса и деградации ---")
print("Step | E_In (J) | E_Out (J) | Rate (mol/s) | CO2 (mg)")
for i in range(6):
    print(f"{i+1:4d} | {e_in_list[i]:8.2f} | {e_out_list[i]:9.2f} | {degradation_rate[i]:12.4f} | {co2_released[i]:8.2f}")