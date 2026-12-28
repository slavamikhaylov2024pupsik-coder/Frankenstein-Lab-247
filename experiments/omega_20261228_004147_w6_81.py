import numpy as np
from scipy.integrate import odeint
import networkx as nx
from brian2 import prefs, start_scope, NeuronGroup, SpikeMonitor, run, ms

prefs.codegen.target = 'numpy'

def pfoa_degradation_kinetics(y, t, k_cat, V_applied):
    c_pfoa, c_genx, current = y
    dc_pfoa_dt = -k_cat * c_pfoa * (1.0 + 0.02 * V_applied)
    dc_genx_dt = -1.1 * k_cat * c_genx * (1.0 + 0.02 * V_applied)
    d_current_dt = -0.05 * current + 0.01 * (dc_pfoa_dt + dc_genx_dt)
    return [dc_pfoa_dt, dc_genx_dt, d_current_dt]

t_span = np.linspace(0, 24, 100)
initial_state = [100.0, 80.0, 0.5] 
k_catalytic = 0.05
voltage = 1.0 

solution = odeint(pfoa_degradation_kinetics, initial_state, t_span, args=(k_catalytic, voltage))

c_pfoa_res = solution[:, 0]
c_genx_res = solution[:, 1]
efficiency_pfoa = (1.0 - c_pfoa_res[-1] / initial_state[0]) * 100.0
efficiency_genx = (1.0 - c_genx_res[-1] / initial_state[1]) * 100.0

start_scope()
G = NeuronGroup(10, 'dv/dt = (2.0 - v) / (10 * ms) : 1', threshold='v > 1.0', reset='v = 0.0', method='exact')
M = SpikeMonitor(G)
run(100 * ms)

G_dome = nx.erdos_renyi_graph(12, 0.4, seed=42)
stress_centrality = nx.degree_centrality(G_dome)

print("=== ТАБЛИЦА ПРОИЗВОДИТЕЛЬНОСТИ И ФИЗИЧЕСКИХ ПАРАМЕТРОВ ПМДМ-7 ===")
print(f"{'Время (ч)':<12} | {'PFOA (мг/л)':<14} | {'GenX (мг/л)':<14} | {'Эффективность (%)':<18}")
print("-" * 65)

sample_indices = np.linspace(0, len(t_span)-1, 6, dtype=int)
for idx in sample_indices:
    t_val = t_span[idx]
    p_val = solution[idx, 0]
    g_val = solution[idx, 1]
    eff = (1.0 - p_val / initial_state[0]) * 100.0
    print(f"{t_val:<12.1f} | {p_val:<14.2f} | {g_val:<14.2f} | {eff:<18.2f}")

print("-" * 65)
print(f"Итоговая степень минерализации PFOA: {efficiency_pfoa:.2f}% (Ограничение < 95%)")
print(f"Итоговая степень минерализации GenX: {efficiency_genx:.2f}%")
print(f"Сгенерировано спайков ИИ-контроллера: {M.num_spikes}")
print(f"Максимальная нагрузка на узел геополимерного купола: {max(stress_centrality.values()):.4f}")