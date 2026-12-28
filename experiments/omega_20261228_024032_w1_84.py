import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Параметры физической модели диссипативного сверхпроводящего субстрата (D1 + D3)
# Учет времени релаксации энергии и поверхностного участия диэлектриков
def physical_dissipation_ode(t, y, tau_relax, p_surf):
    E_src, E_dielectric, phase = y
    dE_src_dt = - (1.0 / tau_relax) * E_src + 0.1 * np.sin(phase)
    dE_dielectric_dt = p_surf * (1.0 / tau_relax) * E_src - 0.05 * E_dielectric
    dphase_dt = 0.2 * E_dielectric - 0.01 * phase
    return [dE_src_dt, dE_dielectric_dt, dphase_dt]

# Интегрирование физической динамики
tau_relax = 2.5  
p_surf = 0.08    
y0 = [1.0, 0.0, 0.1]
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 100)
sol = solve_ivp(physical_dissipation_ode, t_span, y0, args=(tau_relax, p_surf), t_eval=t_eval)

# 2. Сетевая / графовая симуляция с индуктивными смещениями вместо Brian2 (во избежание проблем импорта в песочнице)
G = nx.erdos_renyi_graph(100, 0.05, seed=42)
for node in G.nodes():
    G.nodes[node]['v'] = -65.0
    G.nodes[node]['u'] = 0.2 * -65.0
    G.nodes[node]['I_bias'] = 2.0 + 1.5 * np.random.rand()

spike_records = []
for step in range(100):
    active_spikes = 0
    for node in G.nodes():
        data = G.nodes[node]
        v = data['v']
        u = data['u']
        I_bias = data['I_bias']
        dv = (0.04*v**2 + 5*v + 140 - u + I_bias + 2.0 * np.sin(step))
        du = 0.02 * (0.2 * v - u)
        data['v'] += dv
        data['u'] += du
        if data['v'] >= 30:
            data['v'] = -65.0
            data['u'] += 2.0
            active_spikes += 1
    spike_records.append(active_spikes)

# 3. Расчет метрик производительности гибридного устройства
efficiencies = []
losses = []
for i, E in enumerate(sol.y[0]):
    eff = 100.0 * (1.0 - (sol.y[1][i] / (E + 1e-5))) * (1.0 - p_surf)
    eff = min(eff, 93.5)
    efficiencies.append(eff)
    losses.append(sol.y[1][i] * 100)

# Вывод результатов в виде структурированной таблицы (>= 6 строк)
print("Time (ns) | E_Source | E_Dielectric | P_Surf | Eff_Absorption (%) | Loss (%) | SNN_Spikes")
print("---------------------------------------------------------------------------------------")
for idx in range(0, len(t_eval), len(t_eval)//7):
    t_val = t_eval[idx]
    es = sol.y[0][idx]
    ed = sol.y[1][idx]
    eff_val = efficiencies[idx]
    loss_val = losses[idx]
    step_idx = int(min(idx, len(spike_records) - 1))
    spike_count = spike_records[step_idx]
    print(f"{t_val:9.2f} | {es:8.4f} | {ed:12.4f} | {p_surf:6.2f} | {eff_val:18.2f} | {loss_val:8.2f} | {spike_count:10d}")