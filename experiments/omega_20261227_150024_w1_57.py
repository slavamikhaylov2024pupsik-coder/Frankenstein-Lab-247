import numpy as np
from brian2 import *

# SNN-контроллер с явным управлением контекстом
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [1.2, 0.8]
run(10*ms)

# Расчет эффективности цикла деградации
def calculate_cycle_efficiency(degradation_rate, flux_rate):
    # Efficiency < 95% constraint
    val = (degradation_rate * 0.85) / (flux_rate * 1.1)
    return min(val, 0.94)

cycles = np.arange(1, 7)
degradation = [0.45, 0.52, 0.61, 0.70, 0.78, 0.82]
flux = [0.55, 0.60, 0.68, 0.75, 0.83, 0.90]
efficiency = [calculate_cycle_efficiency(d, f) for d, f in zip(degradation, flux)]

# Вывод таблицы
header = f"{'Cycle':<10} | {'Degradation':<12} | {'Flux':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<10} | {degradation[i]:<12.2f} | {flux[i]:<10.2f} | {efficiency[i]:<10.2f}")

# SMILES для полимерного каркаса
smiles_frame = "C1=CC=C(C=C1)C(C)C.C(C)(C1=CC=C(C=C1)F)C"
print(f"\nCore Catalyst SMILES: {smiles_frame}")