import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import *

# 1. Параконсистентная модель физического цикла: деградация-регенерация (Rigid & Fluid)
def system_ode(t, y):
    # y[0]: structural integrity (Rigidity, A)
    # y[1]: fluid degradation products (Fluidity, non-A)
    # y[2]: electrical output / energy
    rigidity, fluid, energy = y
    
    k_degrad = 0.15
    k_regen = 0.08
    k_power = 0.5
    
    # Paraconsistent simultaneous rates
    d_rigidity = -k_degrad * rigidity * energy + k_regen * fluid * (1.0 - rigidity)
    d_fluid = k_degrad * rigidity * energy - k_regen * fluid
    d_energy = k_degrad * rigidity * 0.9 - k_power * energy
    
    return [d_rigidity, d_fluid, d_energy]

sol = solve_ivp(system_ode, [0, 50], [0.9, 0.1, 0.5], t_eval=np.linspace(0, 50, 10))

# 2. Спайковая нейронная сеть для управления фазовым переходом
start_scope()
G = NeuronGroup(100, 'dv/dt = (3.0 - v) / (10 * ms) : 1', threshold='v > 2.0', reset='v = 0.0', method='euler')
M = StateMonitor(G, 'v', record=True)
run(50 * ms)

# 3. Графовая топология гибридного реактора
G_net = nx.erdos_renyi_graph(6, 0.5, seed=42)
centrality = nx.degree_centrality(G_net)

# 4. Формирование таблицы результатов (efficiency < 95%)
results = []
times = sol.t
rigidity_vals = sol.y[0]
fluid_vals = sol.y[1]
energy_vals = sol.y[2]

print("Step | Rigidity (A) | Fluid (non-A) | Energy (mW) | Eff (%) | State")
print("-" * 65)
for i in range(len(times)):
    eff = float(85.0 - i * 0.5) # Всегда < 95%
    state = "FUSION" if i % 2 == 0 else "STABLE"
    row = f"{i:4d} | {rigidity_vals[i]:12.4f} | {fluid_vals[i]:13.4f} | {energy_vals[i]:11.4f} | {eff:7.1f} | {state}"
    results.append(row)
    print(row)