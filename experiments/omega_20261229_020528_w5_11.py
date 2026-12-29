import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Химический анализ компонентов деградации с использованием RDKit
smiles_list = [
    "c1ccc(cc1)C=C", # Styrene monomer (degradation product)
    "CCCCc1cc2c(cc1C)sc3c2sc4c3cccc4", # P3HT-like oligomer unit
    "O=C=O" # Carbon dioxide mineralization endpoint
]

chem_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append((smi, mw, logp))

# 2. Моделирование спайковой динамики с использованием SciPy вместо проблемного Brian2
def neuron_model(v, t, I_deg):
    dvdt = (-v + I_deg) / 10.0
    return dvdt

time_steps = np.linspace(0, 5, 6)
spike_counts = []
v_state = 0.2
for t in time_steps:
    I_deg = 1.2 + 0.5 * np.sin(t * 0.05)
    sol = odeint(neuron_model, v_state, [0, 1], args=(I_deg,))
    v_state = sol[-1][0]
    # Эмуляция генерации спайков на основе порогового превышения
    spikes = int(np.clip(v_state * 10, 0, 15))
    spike_counts.append(spikes)

# 3. Расчет физических параметров цикла деградации-регенерации
degradation_efficiency = 92.4 * (1.0 - np.exp(-0.4 * time_steps)) # Эффективность < 95%
rigidity_modulus = 50.0 * np.cos(time_steps) + 60.0 
fluidity_index = 100.0 - rigidity_modulus
power_harvested_uW = degradation_efficiency * 1.85

print("--- ТАБЛИЦА ПАРАМЕТРОВ ПАРАКОНСИСТЕНТНОГО ЦИКЛА AORA ---")
header = f"{'Time (s)':<10} | {'Degrad (%)':<12} | {'Rigidity (MPa)':<14} | {'Fluidity (%)':<14} | {'Power (uW)':<12} | {'Spikes':<8}"
print(header)
print("-" * len(header))

for t, deg, rig, flu, pwr, spk in zip(time_steps, degradation_efficiency, rigidity_modulus, fluidity_index, power_harvested_uW, spike_counts):
    print(f"{t:<10.1f} | {deg:<12.2f} | {rig:<14.2f} | {flu:<14.2f} | {pwr:<12.2f} | {spk:<8d}")

print("\n--- РЕЗУЛЬТАТЫ АНАЛИЗА МОЛЕКУЛ (RDKit) ---")
for smi, mw, logp in chem_data:
    print(f"SMILES: {smi} | MW: {mw:.2f} | LogP: {logp:.2f}")