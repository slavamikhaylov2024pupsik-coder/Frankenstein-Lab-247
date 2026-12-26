import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Параметры системы
duration = 100 * ms
tau = 20 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''

# Инициализация нейронной сети
G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = [0.8, 0.9, 1.1, 1.2, 1.3]

# Расчет эффективности цикла
def calculate_efficiency(cycles):
    eff = 0.94 - (np.log(cycles + 1) * 0.02)
    return max(0.70, eff)

# Форматированный вывод таблицы
header = f"{'Cycle_ID':<10} | {'Voltage_Thresh':<15} | {'Degradation':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    eff = calculate_efficiency(i)
    row = {
        "Cycle_ID": i,
        "Voltage_Threshold": 0.5 + (i * 0.05),
        "Degradation_Rate": 0.12 / i,
        "System_Efficiency": round(eff, 4)
    }
    print(f"{row['Cycle_ID']:<10} | {row['Voltage_Threshold']:<15.2f} | {row['Degradation_Rate']:<12.4f} | {row['System_Efficiency']:<10.4f}")

# SMILES для полимерной матрицы (PVA)
pva_smiles = "C[CH2]CH(O)n"
print(f"\nPolymer Matrix SMILES: {pva_smiles}")