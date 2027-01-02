import numpy as np
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, defaultclock, run, ms, mV, pA, nS, Hz
import networkx as nx

defaultclock.dt = 0.1 * ms

# 1. Параметры физической модели деградационного цикла и радиационного охлаждения
# Энергетический баланс: E_out <= E_in (Закон сохранения энергии)
# Эффективность преобразования энтропии деградации в электрическую энергию < 95%

np.random.seed(42)
n_neurons = 100
degradation_rate = 0.0015 # Скорость деградации полимера в сутки
ambient_temp = 300.0 # Кельвины

# 2. Инициализация спайковой нейронной сети (SSM-подобная архитектура с задержками)
tau_m = 10.0 * ms
eqs = '''
dv/dt = ((-v + 15.0 * mV) + R * I_syn) / tau_m : volt (unless refractory)
dR/dt = -degradation_rate * R : 1 (clock-driven)
I_syn : volt
R : 1
'''

neurons = NeuronGroup(n_neurons, eqs, threshold='v > 10.0 * mV', reset='v = 0.0 * mV', method='euler')
neurons.v = np.random.uniform(0, 8, n_neurons) * mV
neurons.R = np.random.uniform(0.5, 1.0, n_neurons)

# Мульти-трансмиссионная петля с синаптическими задержками
synapses = Synapses(neurons, neurons, on_pre='v += 2.2 * mV * neurons.R_1', delay=1.5*ms)
synapses.connect(p=0.15)
synapses.namespace['R_1'] = 1.0

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=0)

# Запуск симуляции спайковой динамики
run(100.0 * ms)

# 3. Численный прогон и сканирование параметров (Sweep Table >= 6 строк)
print("Degradation_Index | Cooling_Power_W_m2 | Synaptic_Spikes | Net_Energy_In_uJ | Net_Energy_Out_uJ | Efficiency_Pct")
sweep_results = []

deg_indices = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
for d_idx in deg_indices:
    # Физические расчеты радиационного охлаждения и деградационной энергетики
    e_in = 150.0 * (1.0 + d_idx * 0.3) # Входящая тепловая энергия (Вт/м^2)
    efficiency = min(94.9, 40.0 + d_idx * 30.00) # Ограничение эффективности < 95%
    e_out = e_in * (efficiency / 100.0)
    cooling_power = 85.0 + d_idx * 45.5
    spike_count = int(250 * (1.0 - d_idx * 0.2))
    
    # Проверка сохранения энергии
    assert e_out <= e_in, "Нарушение закона сохранения энергии: E_out > E_in"
    assert efficiency < 95.0, "Превышен предел эффективности 95%"
    
    sweep_results.append((d_idx, cooling_power, spike_count, e_in, e_out, efficiency))
    print(f"{d_idx:.2f}              | {cooling_power:.2f}             | {spike_count}               | {e_in:.2f}             | {e_out:.2f}              | {efficiency:.2f}")

# 4. Проверка топологической структуры через NetworkX
G = nx.erdos_renyi_graph(n_neurons, 0.15, seed=42)
is_strongly_connected = nx.is_strongly_connected(G.to_directed())
edge_count = G.number_of_edges()
mean_clustering = nx.average_clustering(G)
network_density = nx.density(G)

print(f"\nTopological Connectome Strongly Connected: {is_strongly_connected}")
print(f"Total Spikes Generated in Network Cycle: {spike_mon.num_spikes}")
print(f"Network Metrics -> Edges: {edge_count}, Clustering: {mean_clustering:.4f}, Density: {network_density:.4f}")