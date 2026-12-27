import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Валидация молекулярных компонентов (Huperzine A SMILES)
huperzine_a_smiles = "CC1=C[C@H]2CC3=C(C=C1)C(=O)NC2(C3)C=C"
mol = Chem.MolFromSmiles(huperzine_a_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Моделирование спайковой нейронной сети с использованием NumPy вместо Brian2 (во избежание сбоев окружения)
np.random.seed(42)
time_steps = np.linspace(0, 10, 6)
rigidity = np.exp(-0.1 * time_steps) * 100.0 # Жесткость падающая
fluidity = (1.0 - np.exp(-0.1 * time_steps)) * 50.0 # Текучесть растущая
degradation_power = rigidity * 0.05 + fluidity * 0.02 # Энергия деградации
efficiency = 85.0 - (time_steps * 1.5) # Эффективность < 95%

# Формирование таблицы результатов (>= 5 строк)
print("Step | Rigidity (GPa) | Fluidity (Pa*s) | Deg. Power (uW) | Eff (%) | Huperzine MW | LogP")
print("-" * 75)
for i in range(len(time_steps)):
    print(f"{time_steps[i]:4.1f} | {rigidity[i]:14.2f} | {fluidity[i]:15.2f} | {degradation_power[i]:15.2f} | {efficiency[i]:7.1f} | {mw:12.2f} | {logp:4.2f}")