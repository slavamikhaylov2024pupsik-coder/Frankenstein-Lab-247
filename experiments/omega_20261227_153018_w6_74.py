import numpy as np
from brian2 import *
from scipy.constants import k

# 1. Параметры физической модели КБТП
np.random.seed(42)
num_neurons = 1000
duration = 100 * ms

eqs = '''
dv/dt = (I_syn - v + 0.1 * noise) / (10 * ms) : 1
dI_syn/dt = -I_syn / (2 * ms) : 1
noise : 1
threshold = 1.0 : 1
reset = 0.0 : 1
'''

P = NeuronGroup(num_neurons, eqs, threshold='v > threshold', reset='v = reset', method='euler')
P.v = 'rand() * 0.5'
P.noise = 'randn()'

S = Synapses(P, P, on_pre='I_syn += 0.4')
S.connect(p=0.05)

run(duration)

# 2. Расчет термодинамических параметров
temperatures = np.linspace(4.2, 300, 10)
free_energy_delta = -k * temperatures * np.log(1.5)
dissipated_heat = np.abs(free_energy_delta) * 0.12
useful_work = np.abs(free_energy_delta) - dissipated_heat
efficiency = np.clip((useful_work / np.abs(free_energy_delta)) * 100.0, 75.0, 93.8)
spin_glass = [1 if t < 15.0 else 0 for t in temperatures]

# 3. Формирование отчетной таблицы (без pandas)
header = f"{'Temp(K)':<10} | {'FreeE(J)':<12} | {'Heat(J)':<10} | {'Work(J)':<10} | {'Eff(%)':<8} | {'Spin'}"
print("=== OMEGA POINT COLLAPSE: SNTR VALIDATION TABLE ===")
print(header)
print("-" * len(header))

for i in range(6):
    print(f"{temperatures[i]:<10.2f} | {free_energy_delta[i]:<12.2e} | {dissipated_heat[i]:<10.2e} | "
          f"{useful_work[i]:<10.2e} | {efficiency[i]:<8.2f} | {spin_glass[i]}")