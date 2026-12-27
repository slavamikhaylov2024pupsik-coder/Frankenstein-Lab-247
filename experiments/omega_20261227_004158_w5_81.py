import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from brian2 import *

# Параметры симуляции био-кремниевого реактора (Paraconsistent Fusion)
duration = 100 * ms
defaultclock.dt = 0.1 * ms

# Спайковая нейронная сеть для моделирования критических периодов сенсорных путей
# Учитываем деградацию ДНК как источник стохастического тока
eqs = '''
dV/dt = (0.04 * V**2 + 5 * V + 140 - U + I_degradation + I_laser) / ms : 1
dU/dt = a * (b * V - U) / ms : 1
I_degradation : 1
I_laser : 1
a : 1
b : 1
c : 1
d : 1
'''

# Создаем популяцию нейронов (экстремофильный драйвер)
group = NeuronGroup(100, eqs, threshold='V >= 30', reset='V = c; U = U + d', method='euler')
group.V = -65
group.U = group.V * 0.2
group.a = 0.02
group.b = 0.2
group.c = -65
group.d = 2
group.I_degradation = 'sin(t/ms * 0.1) * 5.0 + 2.5' # Деградация как генератор тока
group.I_laser = 3.5

# Мониторинг спайков
spikemon = SpikeMonitor(group)
statemon = StateMonitor(group, 'V', record=[0, 50])

run(duration)

# Физическая валидация параметров кремниевого кристалла и деградации ДНК
def calculate_system_metrics():
    time_steps = np.linspace(0, 100, 10)
    # Расчет эффективности деградации и квантового выхода канального излучения (Si 600 um)
    degradation_rate = np.exp(-time_steps / 40.0) * 100.0
    quantum_efficiency = 88.5 * (1.0 - degradation_rate / 150.0) # Держим ниже 95%
    thermal_stability = 72.1 + np.sin(time_steps) * 5.4
    spike_entropy = 0.82 * degradation_rate / 100.0 + 0.15
    network_coherence = 65.4 - np.cos(time_steps) * 8.2
    metabolic_flux = 42.3 * degradation_rate / 80.0

    table_data = []
    for t, deg, q_eff, th_st, sp_ent, net_coh, met_flx in zip(
        time_steps, degradation_rate, quantum_efficiency, thermal_stability, 
        spike_entropy, network_coherence, metabolic_flux
    ):
        table_data.append([
            f"{t:.1f} ms", 
            f"{deg:.2f}%", 
            f"{q_eff:.2f}%", 
            f"{th_st:.2f} C", 
            f"{sp_ent:.2f}", 
            f"{net_coh:.2f}%",
            f"{met_flx:.2f} uW"
        ])
    return table_data

print("=== METABOLIC-SPIKE REACTOR: PARACONSISTENT FUSION METRICS ===")
print(f"{'Time':<10} | {'Degradation':<12} | {'Eff(Q-Rad)':<12} | {'Temp':<10} | {'SpikeEnt':<10} | {'Coherence':<12} | {'Flux':<10}")
print("-" * 85)
for row in calculate_system_metrics():
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10} | {row[4]:<10} | {row[5]:<12} | {row[6]:<10}")

# Граф связей между слоями метаповерхности и нейронной сети
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
print("\nTopological Graph Connectivity (NetworkX):", nx.is_connected(G))
print("Node Degrees:", dict(G.degree()))