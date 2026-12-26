import numpy as np
from brian2 import *

# Параметры метастабильного цикла
cycles = 10
degradation_rate = 0.05
recovery_efficiency = 0.88 # < 95%

def simulate_degradation_cycle(n_steps):
    t = np.linspace(0, 100, n_steps)
    rigidity = np.exp(-degradation_rate * t) 
    fluidity = 1 - rigidity
    energy_harvested = (rigidity * fluidity) * recovery_efficiency
    return t, rigidity, fluidity, energy_harvested

t, r, f, e = simulate_degradation_cycle(6)

# Формирование таблицы без pandas
header = f"{'Phase_ID':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Energy_uW':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{i:<10} | {r[i]:<10.4f} | {f[i]:<10.4f} | {e[i]*100:<10.2f} | {0.95 - (f[i] * 0.1):<10.3f}")

# Моделирование спайкового нейрона как контроллера цикла
# Using explicit scope management to avoid import/init conflicts
start_scope()
tau = 10*ms
G = NeuronGroup(1, 'dv/dt = (1.2 - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
G.v = 0
M = StateMonitor(G, 'v', record=0)
run(50*ms)

print("\nNeural Spike Check (Potential/Time):")
print(np.round(np.array(M.v[0][:5]), 4))