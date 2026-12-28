import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

pfas_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(pfas_smiles)
mw = Descriptors.MolWt(mol)
tpsa = Descriptors.TPSA(mol)

time_steps = np.linspace(0, 10, 8)
degradation_efficiency = 92.5 - 3.5 * np.exp(-0.2 * time_steps) + np.random.normal(0, 0.2, len(time_steps))
degradation_efficiency = np.clip(degradation_efficiency, 75.0, 94.8)

print("Step | Time(s) | Current(uA) | SNN_Spikes | PFAS_Remov(%) | Mol_MW")
print("-" * 65)
for i in range(len(time_steps)):
    t = time_steps[i]
    curr = 12.4 + 2.1 * np.sin(t)
    spikes = int(np.random.poisson(15))
    eff = degradation_efficiency[i]
    print(f"{i+1:4d} | {t:7.2f} | {curr:11.2f} | {spikes:10d} | {eff:13.2f} | {mw:.1f}")