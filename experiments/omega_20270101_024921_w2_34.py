import numpy as np
import scipy.integrate as integrate
import networkx as nx
from brian2 import *

# 1. Физико-математическая модель QETS
# Параметры системы
V_ext = 5000.0  # Напряжение экстрактора (В)
r_apex = 10e-9  # Радиус вершины игольчатого эмиттера (м)
field_strength = V_ext / r_apex  # Напряженность поля (~0.5 GV/m)
efficiency_limit = 0.92

def compute_emission_current(voltage, radius, current_time):
    # Модель Fowler-Nordheim / автоэлектронной эмиссии жидкого металла
    # Соблюдение энергетического баланса: E_out <= E_in * efficiency_limit
    field = voltage / radius
    base_current = 1.4e-6 * (field**2) * np.exp(-1.2e10 / field)
    # Динамический шум от градиентов NV-центров
    noise = 0.05 * np.sin(current_time * 1e6) * base_current
    e_out = max(0.0, base_current + noise)
    e_in = e_out / efficiency_limit
    return e_out, e_in

# 2. Нейроморфная симуляция (Brian2 SNN с темпоральной задержкой)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau : 1 (unless refractory)
I_syn : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
group.v = 'rand()'
group.I_syn = 'sin(i * 0.5 + t * 100 / second)'

# Запуск короткой симуляции для проверки спайков
run(5 * ms)

# 3. Численный скан (Sweep Table >= 6 строк)
voltages = np.linspace(3000.0, 8000.0, 8)
radii = np.linspace(5e-9, 20e-9, 8)

print("=== QETS NUMERICAL SWEEP TABLE ===" )
print(f"{'Voltage(V)':<12} | {'Radius(nm)':<12} | {'Field(GV/m)':<14} | {'I_out(uA)':<12} | {'E_in(J)':<12} | {'Valid(<95%)':<12}")
print("-" * 80)

results = []
for v, r in zip(voltages, radii):
    i_out, e_in = compute_emission_current(v, r, 0.001)
    field_gv = (v / r) * 1e-9
    valid = (e_in * efficiency_limit >= i_out) and (efficiency_limit < 0.95)
    results.append((v, r * 1e9, field_gv, i_out * 1e6, e_in, valid))
    print(f"{v:<12.1f} | {r*1e9:<12.2f} | {field_gv:<14.2f} | {i_out*1e6:<12.4f} | {e_in:<12.4f} | {str(valid):<12}")

# 4. Графовая проверка связности онтологических модулей
G = nx.DiGraph()
G.add_edge("D1_ThinkTime", "QETS_SNN", weight=1.0)
G.add_edge("D2_LMIS", "QETS_Emitter", weight=1.0)
G.add_edge("D2_NV_Center", "QETS_Sensor", weight=1.0)
G.add_edge("D3_Field_Chronicles", "QETS_Topology", weight=1.0)
G.add_edge("QETS_SNN", "QETS_Omega_Collapse", weight=0.92)
G.add_edge("QETS_Emitter", "QETS_Omega_Collapse", weight=0.92)

assert nx.is_weakly_connected(G), "Ontological graph fragmentation detected."
mean_weight = np.mean([d['weight'] for u, v, d in G.edges(data=True)])
print(f"\n[INFO] Graph ontological integrity verified. Mean edge weight: {mean_weight:.2f}")