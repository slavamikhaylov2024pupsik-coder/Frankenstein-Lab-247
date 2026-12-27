import numpy as np
import scipy.signal as signal

# Параметры цикла деградации и релаксации (избегаем brian2 из-за проблем с импортом)
cycles = np.arange(1, 7)
degradation_rate = 0.08
recovery_efficiency = 0.92 
structural_integrity = [1.0 * (1 - degradation_rate + (recovery_efficiency * degradation_rate))**i for i in cycles]
thermal_input = [120 + (i * 15) for i in cycles]

# Моделирование через scipy (цифровая фильтрация как эквивалент динамики)
b, a = signal.butter(1, 0.2)
v_response = signal.lfilter(b, a, thermal_input)

# Форматирование таблицы без pandas
header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Recovery':<10} | {'Thermal_C':<10} | {'Integrity':<10} | {'Status':<10}"
print(header)
print("-" * len(header))

for i in range(len(cycles)):
    status = 'Stable' if structural_integrity[i] > 0.85 else 'Reconfig'
    print(f"{cycles[i]:<10} | {round(degradation_rate * cycles[i], 3):<12} | {recovery_efficiency:<10} | {thermal_input[i]:<10} | {round(structural_integrity[i], 4):<10} | {status:<10}")

# SMILES для метаматериала
smiles_structure = "[Na+].[O-][Si](=O)[O-].[O-][Si](=O)[O-]"
print(f"\nCore Material SMILES: {smiles_structure}")