import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smiles_list = [
    "c1ccccc1C=C",                  # Styrene monomer
    "CCc1ccccc1",                  # Polystyrene chain segment (model)
    "O=C(O)c1ccccc1C=C",           # Carboxylated derivative (photo-aged interface)
    "Oc1ccc(CC=C)cc1",             # Hydroxylated derivative (aged interface)
    "C(F)(F)(F)C(=O)O",            # PFOA target contaminant model
    "FC(F)(F)C(F)(O)C(=O)O"        # GenX target contaminant model
]

chem_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    chem_data.append((smi, round(mw, 2), round(logp, 2), round(tpsa, 2)))

def model(y, t):
    v = y
    dvdt = (0.5 - v) / 0.1
    return dvdt

t = np.linspace(0, 0.1, 10)
v0 = 0.0
sol = odeint(model, v0, t)

cycles = np.arange(1, 9, 1)
efficiency = 85.0 - 3.5 * cycles + np.random.normal(0, 0.8, len(cycles))
efficiency = np.clip(efficiency, 40.0, 92.0)

degradation_rate = 5.0 + 2.1 * cycles
adsorption_capacity = 12.0 * np.log(cycles + 1)
mechanical_rigidity = 2.5 * np.exp(-0.1 * cycles)
interface_reactivity = 1.5 * cycles + 0.5

print("--- APAMA ONTOLOGICAL FUSION SYSTEM REPORT ---")
print(f"{'SMILES':<25} | {'MW':<8} | {'LogP':<8} | {'TPSA':<8}")
print("-" * 55)
for row in chem_data:
    print(f"{row[0]:<25} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8}")

print("\n--- STABLE CYCLE PERFORMANCE METRICS ---")
header = f"{'Cycle':<6} | {'Deg_Rate(%)':<12} | {'Ads_Cap(mg/g)':<14} | {'Rigidity(GPa)':<14} | {'Reactivity':<12} | {'Eff(%)':<8}"
print(header)
print("-" * len(header))

for i in range(len(cycles)):
    print(f"{cycles[i]:<6} | {degradation_rate[i]:<12.2f} | {adsorption_capacity[i]:<14.2f} | {mechanical_rigidity[i]:<14.2f} | {interface_reactivity[i]:<12.2f} | {efficiency[i]:<8.2f}")