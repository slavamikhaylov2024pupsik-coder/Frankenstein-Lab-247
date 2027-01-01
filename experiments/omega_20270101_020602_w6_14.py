import numpy as np
import networkx as nx
from brian2 import *

# Параметры симуляции
duration = 100 * ms
defaultclock.dt = 0.1 * ms

# Моделирование спайковой нейронной сети управления (SNN)
eqs = '''
v : 1
dv/dt = ((-v + I) / (10 * ms)) : 1 (unless refractory)
I : 1
'''
neurons = NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=5*ms, method='exact')
neurons.v = 'rand()'
neurons.I = 'sin(2 * pi * t / (50 * ms)) + 1.2'

spikemon = SpikeMonitor(neurons)
rateimon = PopulationRateMonitor(neurons)

run(duration)

# Физическая модель деградации и восстановления
# E_out <= E_in (КПД < 95%)
steps = 10
efficiency_limit = 0.90  # строго менее 95%

time_arr = np.linspace(0, 1.0, steps)
input_energy = np.linspace(10.0, 100.0, steps) # Дж
degradation_loss = input_energy * 0.15
useful_work = (input_energy - degradation_loss) * efficiency_limit
rigidity_index = np.exp(-time_arr) * 0.5 + 0.5 

print("--- NUMERICAL SWEEP TABLE ---")
print("Step | Input_E(J) | Loss(J) | Useful_W(J) | Rigidity | Efficiency")
print("-" * 65)
for i in range(steps):
    eff = useful_work[i] / input_energy[i]
    print(f"{i+1:4d} | {input_energy[i]:10.2f} | {degradation_loss[i]:7.2f} | {useful_work[i]:11.2f} | {rigidity_index[i]:8.4f} | {eff:10.4f}")

# Граф связности DMN для управления параметрами (гарантируем наличие связей)
G = nx.erdos_renyi_graph(10, 0.6)
while not nx.is_connected(G):
    G = nx.erdos_renyi_graph(10, 0.6)
assert len(G.edges) > 0, "Graph must have edges"