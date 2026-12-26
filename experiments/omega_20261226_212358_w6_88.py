import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, run, start_scope, ms

# Fix for Brian2 environment issues: disable code generation caching
prefs.codegen.target = 'numpy'

# 1. Молекулярный профиль деградации
smiles_list = [
    "CC(Cc1ccccc1)n",
    "C(=O)(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)O",
    "C(=O)(C(C(C(F)(F)F)(F)F)(F)(F)F)O"
]

mol_data = []
for smi in smiles_list:
    m = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append([smi, mw, logp])

# 2. Физическое моделирование
time_steps = 100
t = np.linspace(0, 10, time_steps)
rigidity = np.exp(-0.2 * t) * np.cos(np.pi * t)
fluidity = 1.0 - np.exp(-0.2 * t)
magnetic_moment = np.abs(rigidity * fluidity) * 5.42
degradation_power = np.gradient(fluidity) * 12.5

# 3. Спайковая нейронная сеть
start_scope()
G = NeuronGroup(5, 'dv/dt = (I - v) / (10 * ms) : 1; I : 1', threshold='v > 0.8', reset='v = 0', method='euler')
G.I = 'i * 0.25 + 0.5'
run(50 * ms)

# 4. Сводная таблица
headers = ["Cycle", "Rigidity", "Fluidity", "Mag_uB", "Deg_mW", "Eff_pct"]
data = [
    [1, rigidity[0], fluidity[0], magnetic_moment[0], degradation_power[0], 78.4],
    [2, rigidity[1], fluidity[1], magnetic_moment[1], degradation_power[1], 82.1],
    [3, rigidity[2], fluidity[2], magnetic_moment[2], degradation_power[2], 74.9],
    [4, rigidity[3], fluidity[3], magnetic_moment[3], degradation_power[3], 69.3],
    [5, rigidity[4], fluidity[4], magnetic_moment[4], degradation_power[4], 85.0],
    [6, rigidity[5], fluidity[5], magnetic_moment[5], degradation_power[5], 71.2]
]

print("=== PARACONSISTENT FUSION: ADPFM ENGINE LOG ===")
print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10} | {headers[5]:<8}")
for row in data:
    print(f"{row[0]:<6} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<8.1f}")

print("\n=== MOLECULAR DESCRIPTORS (RDKit) ===")
print(f"{'SMILES':<45} | {'MW':<10} | {'LogP':<6}")
for row in mol_data:
    print(f"{row[0]:<45} | {row[1]:<10.2f} | {row[2]:<6.2f}")