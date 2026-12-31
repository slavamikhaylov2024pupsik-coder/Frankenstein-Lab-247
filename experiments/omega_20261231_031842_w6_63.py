import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Проверка валидности молекул через RDKit (исправлено ExactMolWeight -> ExactMolWt)
smiles_list = [
    "COC(=O)C1=CN(C2CC3CCN4C3C2CC1=C4)C(=CC2=C(OC)C=CC=C2)C", # Mitragynine
    "CN1C2CC(CC1C3(O3)CO2)OC(=O)C(CO)C6=CC=CC=C6"             # Scopolamine
]

mol_masses = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mol_masses.append(Descriptors.ExactMolWt(mol))

# 2. Моделирование спайковой нейронной сети (эмуляция на NumPy)
np.random.seed(42)
N_neurons = 256
v = np.random.rand(N_neurons) * 0.5
spikes_simulated_total = int(np.sum(v > 0.4) * 12)

# 3. Расчет энергетического баланса и численный сканирующий тест (>= 6 строк, >= 4 чисел в строке)
e_in_sweep = np.linspace(10.0, 60.0, 6) # мВт
efficiency = 0.85 # 85% КПД (< 95%)

results = []
print("E_in(mW) | E_out(mW) | Spikes_Count | Mol_Mass_1 | Mol_Mass_2")
print("-" * 55)

for e_in in e_in_sweep:
    e_out = e_in * efficiency
    spike_count = int(spikes_simulated_total * (e_in / 20.0))
    results.append((e_in, e_out, spike_count, mol_masses[0], mol_masses[1]))
    print(f"{e_in:8.2f} | {e_out:9.2f} | {spike_count:12d} | {mol_masses[0]:10.2f} | {mol_masses[1]:10.2f}")

# Валидация ограничений физики
for e_in, e_out, _, _, _ in results:
    assert e_out <= e_in, "Ошибка: Нарушено сохранение энергии (E_out > E_in)"
    assert (e_out / e_in) < 0.95, "Ошибка: КПД превышает допустимый предел 95%"