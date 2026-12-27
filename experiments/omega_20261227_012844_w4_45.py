import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

vinyl_polysac_smiles = "C=CSi(C)(C)O[Si](C)(C)OC(=O)Oc1ccc(cc1)Si(C)(C)O[Si](C)(C)C=C"
mol = Chem.MolFromSmiles(vinyl_polysac_smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

time_steps = np.linspace(0, 10, 10)
degradation_rate = np.exp(-0.2 * time_steps) * 100 
energy_harvested = (100 - degradation_rate) * 0.85   
neural_activity = np.array([5.0 for _ in time_steps]) * energy_harvested / 10.0
regeneration_efficiency = 70.0 + 15.0 * np.sin(time_steps) 
regeneration_efficiency = np.clip(regeneration_efficiency, 0, 94.5) 

print("=== ОНТОЛОГИЧЕСКИЙ ОТЧЕТ R&D АРХИТЕКТОРА ==<>")
print(f"Молекулярный вес базового мономерного блока: {mol_weight:.2f} g/mol")
print(f"Коэффициент распределения (LogP): {logp:.2f}")
print("\nДинамика паранепротиворечивого цикла (Деградация -> Энергия -> Сеть -> Регенерация):")
header = f"{'Time_Step':<12} | {'Integrity_%':<14} | {'Energy_J':<12} | {'Spike_Hz':<10} | {'Regen_%':<10} | {'State_Paradox':<15}"
print(header)
print("-" * len(header))
for i in range(len(time_steps)):
    row = f"{time_steps[i]:<12.2f} | {degradation_rate[i]:<14.2f} | {energy_harvested[i]:<12.2f} | {neural_activity[i]:<10.2f} | {regeneration_efficiency[i]:<10.2f} | {'Rigid & Fluid':<15}"
    print(row)