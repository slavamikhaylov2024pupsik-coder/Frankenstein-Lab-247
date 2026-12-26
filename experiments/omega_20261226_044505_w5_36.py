import numpy as np
import brian2
from brian2 import ms, mV, volt, NeuronGroup, start_scope

# Параметры метаболической петли
toxin_load = np.array([10.5, 20.2, 45.1, 80.3, 120.5, 150.2])
efficiency = np.array([0.92, 0.91, 0.90, 0.88, 0.85, 0.82])

def calculate_structural_rigidity(load, eff):
    return load * eff * 0.05

rigidity = calculate_structural_rigidity(toxin_load, efficiency)
degradation_rate = toxin_load * efficiency
fluidity_state = 1 - (rigidity / np.max(rigidity))

# Вывод таблицы
header = f"{'Load':<15} | {'Eff':<10} | {'Rigidity':<10} | {'Rate':<10} | {'Fluidity':<10}"
print(header)
print("-" * len(header))
for i in range(len(toxin_load)):
    print(f"{toxin_load[i]:<15.2f} | {efficiency[i]:<10.2f} | {rigidity[i]:<10.2f} | {degradation_rate[i]:<10.2f} | {fluidity_state[i]:<10.2f}")

# Моделирование нейронной сети
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - 10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > 20*mV', reset='v = 0*mV')
group.I = [0.1, 0.2, 0.4, 0.7, 0.9, 1.1] * volt

def validate_cycle(rigidity_vals):
    stability = np.diff(rigidity_vals)
    return np.all(stability > 0)

print(f"\nSystem Stability Check (Strictly Increasing Rigidity): {validate_cycle(rigidity)}")