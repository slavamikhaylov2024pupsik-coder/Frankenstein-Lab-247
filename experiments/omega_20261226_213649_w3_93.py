import numpy as np
from brian2 import *

# Параметры мета-материала ZrTe5/PS
n_steps = 100
degradation_rate = 0.042
efficiency = 0.88
strain_factor = 0.15

def simulate_energy_cycle(steps):
    data = []
    energy_store = 100.0
    for i in range(steps):
        delta_e = energy_store * degradation_rate * efficiency
        loss = delta_e * 0.12
        energy_store = energy_store + delta_e - loss
        data.append([i, round(energy_store, 2), round(delta_e, 3), round(loss, 3), degradation_rate*100, efficiency*100])
    return data

results = simulate_energy_cycle(n_steps)

# Вывод таблицы без pandas
header = f"{'Step':<6} | {'Energy':<10} | {'Gain':<8} | {'Loss':<8} | {'Deg_%':<6} | {'Eff_%':<6}"
print(header)
print("-" * len(header))
for row in results[::20]:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<8} | {row[3]:<8} | {row[4]:<6} | {row[5]:<6}")

# Нейроморфная архитектура
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = '0.5 * rand()'
run(10*ms)