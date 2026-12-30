import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Валидация молекулярного каркаса деградации поллютанта (GenX / PFAS фрагмент) через RDKit
smiles_fragment = "C(C(C(=O)O)(F)F)(F)(F)O" # Фрагмент полифторированного эфира
mol = Chem.MolFromSmiles(smiles_fragment)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

print(f"--- RDKit Молекулярный Анализ ---")
print(f"SMILES: {smiles_fragment}")
print(f"Молекулярная масса: {mol_weight:.2f} Да")
print(f"LogP: {logp:.2f}")
print(f"TPSA: {tpsa:.2f} Å²")

# 2. Физическое моделирование энергобаланса и кинетики (Energy conservation: E_out <= E_in)
# Интенсивность света (Вт/м^2), Эффективность < 95%
light_intensity = np.linspace(100.0, 1000.0, 6) # Вт/м^2
max_efficiency = 0.384 # 38.4%
photon_to_electron_conversion = 0.85

e_in_list = light_intensity * 1.5 # условная площадь захвата 1.5 м^2
e_out_list = e_in_list * max_efficiency * photon_to_electron_conversion
efficiency_check = (e_out_list / e_in_list) * 100.0

sweep_data = pd.DataFrame({
    'Light_Intensity_W_m2': light_intensity,
    'Energy_In_J': e_in_list,
    'Energy_Out_J': e_out_list,
    'Efficiency_Percent': efficiency_check
})

print("\n--- Числовая развертка (Sweep Table) ---")
print(sweep_data.to_string(index=False))

# 3. Нейроморфная симуляция (Brian2 Spiking Neural Network для ионных спайков бетона)
start_scope()

# Модель Leaky Integrate-and-Fire (LIF) для ионно-бетонного нейрона
tau = 10*ms
eqs = '''
dv/dt = (-v + I_stim*1*ohm) / tau : volt (unless refractory)
I_stim : amp
'''

# Входной ток зависит от энергии фотодеградации поллютантов
input_currents = (e_out_list / 100.0) * nA 
G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v -70*mV', refractory=5*ms, method='exact')
G.v = -70*mV
G.I_stim = input_currents

mon = SpikeMonitor(G)

run(50*ms)

print("\n--- Результаты спайковой нейронной сети ---")
print(f"Всего зафиксировано спайков в сети: {mon.num_spikes}")
for i in range(len(mon.i)):
    print(f"Нейрон {mon.i[i]} сгенерировал спайк в момент времени {mon.t[i]}")