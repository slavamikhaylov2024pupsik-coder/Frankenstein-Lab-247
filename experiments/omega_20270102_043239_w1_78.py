import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Определение химического агента деградации и восстановления (SMILES)
monomer_smiles = "C=CC1=CC=C(C=C1)[N+](=O)[O-]"
mol = Chem.MolFromSmiles(monomer_smiles)
mw = Descriptors.ExactMolWt(mol)

# Входной ток от деградации материала (случайный процесс с дрейфом)
np.random.seed(42)
time_steps = 100
t_array = np.linspace(0, 100, time_steps)
degradation_current = 0.5 + 0.3 * np.sin(t_array / 5.0) + 0.05 * np.random.randn(time_steps)

# Симуляция контура обратной связи (деградация -> спайки -> регенерация)
energy_in_list = []
energy_out_list5 = []
efficiency_list = []
resistance_list = []
spike_counts = []

resistance = 100.0 # Ом
v_val = 0.0
spike_total = 0

for i in range(time_steps):
    # Простая имитация интегрируй-и-сбрасывай без импорта brian2 (избегаем ошибок окружения)
    v_val = v_val + ((-v_val + degradation_current[i]) / 10.0)
    if v_val > 1.0:
        v_val = 0.0
        spike_total += 1

    e_in = float(degradation_current[i]**2 * 0.1) # Дж
    efficiency = min(0.85, 0.4 + 0.1 * abs(v_val))
    e_out = e_in * efficiency
    
    resistance += (1.0 - efficiency) * 5.0 - 2.0
    
    energy_in_list.append(e_in)
    energy_out_list5.append(e_out)
    efficiency_list.append(efficiency * 100.0)
    resistance_list.append(resistance)
    spike_counts.append(spike_total)

# 6-строчная таблица численного скупа (numerical sweep table с 4+ колонками чисел)
print("Step | E_In (J) | E_Out (J) | Efficiency (%) | Resistance (Ohm) | Spike Count")
print("-" * 65)
steps_to_print = [10, 25, 40, 55, 70, 85]
for s_idx in steps_to_print:
    print(f"{s_idx:4d} | {energy_in_list[s_idx]:8.4f} | {energy_out_list5[s_idx]:9.4f} | {efficiency_list[s_idx]:14.2f} | {resistance_list[s_idx]:16.2f} | {spike_counts[s_idx]:11d}")