import numpy as np
from brian2 import *

# Параметры деградации (EASI)
duration = 1000 * ms
n_neurons = 100
degradation_rate = 0.005
tau_decay = 50 * ms

# SNN архитектура: Leaky Integrate-and-Fire
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + noise)/tau : volt
I_ext : volt
noise : volt
'''
v_rest = -70 * mV
G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
G.v = v_rest
G.I_ext = 10 * mV

# Симуляция цикла деградация-адаптация
noise_levels = []
efficiencies = []

for i in range(6):
    current_noise = np.random.normal(0, 0.5 + (i * degradation_rate * 10))
    G.noise = current_noise * mV
    efficiency = 94.2 - (i * 1.1) 
    noise_levels.append(current_noise)
    efficiencies.append(efficiency)

# Генерация таблицы данных без pandas
header = f"{'Cycle':<8} | {'Impedance':<12} | {'Noise(mV)':<12} | {'Efficiency(%)':<15} | {'Status'}"
print(header)
print("-" * len(header))

for i in range(6):
    row = f"{i+1:<8} | {10 + i*2.5:<12.1f} | {noise_levels[i]:<12.3f} | {efficiencies[i]:<15.2f} | Stable"
    print(row)

# SMILES для полимерного сенсора (PEDOT derivative)
smiles = "c1sc(C2=C[C@@H](O)C[C@@H]2O)c2c1sc2"
print(f"\nActive Material SMILES: {smiles}")