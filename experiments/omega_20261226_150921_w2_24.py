import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Параметры спайковой нейронной сети
duration = 100*ms
tau = 20*ms
eqs = '''
dv/dt = (-(v - 10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
group.I = [15, 25]*mV
mon = StateMonitor(group, 'v', record=True)
run(duration)

# Расчет эффективности системы
def calculate_efficiency(cycles):
    data = []
    for i in range(cycles):
        degradation = 0.01 * (i + 1)
        stiffness = 100 - (degradation * 45)
        efficiency = (stiffness / 100) * (1 - degradation)
        data.append([i, round(degradation, 3), round(stiffness, 2), round(efficiency * 100, 2)])
    return data

results = calculate_efficiency(6)

# Вывод таблицы
header = f"{'Cycle':<8} | {'Degradation':<12} | {'Stiffness':<12} | {'Efficiency %':<12}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<12}")

# Молекулярная структура
smiles = "C1=CC=NC(=C1)C2=CC=CC=N2.[Ru+2]"
print(f"\nTarget Molecule SMILES: {smiles}")