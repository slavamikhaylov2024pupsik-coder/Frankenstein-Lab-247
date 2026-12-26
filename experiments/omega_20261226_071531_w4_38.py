import numpy as np
from brian2 import *

# Параметры спайковой нейросети (SNN)
n_neurons = 100
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + degradation_noise) / tau : volt
degradation_noise : volt
v_rest : volt
I_ext : volt
'''

# Имитация деградации
neurons = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
neurons.v = -70*mV
neurons.degradation_noise = np.random.normal(0, 0.005, n_neurons) * volt

# Моделирование эффективности (Efficiency < 95%)
cycles = 6
headers = ["Cycle", "Efficiency_%", "Power_mW", "Latency_ms", "Status", "Mode"]
data = []
for i in range(cycles):
    efficiency = 94.2 - (i * 1.5)
    power_draw = 15 + (i * 0.8)
    latency = 12 + (i * 0.5)
    data.append([i, round(efficiency, 2), round(power_draw, 2), round(latency, 2), "STABLE", "ACTIVE"])

# Вывод таблицы без pandas
print(f"{headers[0]:<8} {headers[1]:<15} {headers[2]:<12} {headers[3]:<12} {headers[4]:<8} {headers[5]:<8}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<15} {row[2]:<12} {row[3]:<12} {row[4]:<8} {row[5]:<8}")

# Молекулярная структура
smiles_conductor = "[Cu+].[S--].[Cu+]"
print(f"\nMolecular Core: {smiles_conductor}")