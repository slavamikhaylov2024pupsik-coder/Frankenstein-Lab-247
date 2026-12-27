import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Параконсистентная модель физического состояния и симуляции цикла деградации-регенерации
# Имитируем спайковую динамику и фазовые переходы с помощью численного решения ОДУ и сетевой топологии

duration = 100.0
t_eval = np.linspace(0, duration, 8)

# Создаем граф связей для симуляции топологии сети нейронов/элементов
G_net = nx.erdos_renyi_graph(n=200, p=0.15, seed=42)
network_density = nx.density(G_net)

def degradation_fluidity_ode(t, y):
    rigidity, monomer, stress = y
    k_degrad = 0.045
    k_synth = 0.038
    
    dr_dt = -k_degrad * stress * rigidity + k_synth * monomer * (1.0 - rigidity)
    dm_dt = k_degrad * stress * rigidity - k_synth * monomer * (1.0 - rigidity)
    ds_dt = 0.01 * (1.0 - rigidity) - 0.02 * monomer
    
    return [dr_dt, dm_dt, ds_dt]

y0 = [0.95, 0.05, 1.25]
sol = solve_ivp(degradation_fluidity_ode, [0, duration], y0, t_eval=t_eval)

efficiencies = []
for i in range(len(sol.t)):
    r = sol.y[0][i]
    m = sol.y[1][i]
    s = sol.y[2][i]
    # Термодинамический КПД цикла строго < 95%
    eff = float(np.clip(45.0 + 35.0 * (r * m) / (s + 0.1) + network_density * 5.0, 10.0, 94.2))
    efficiencies.append(eff)

print("Time(s) | Rigidity(A) | Fluidity(not-A) | Stress(GPa) | Cycle Efficiency(%)")
print("-" * 65)
for idx, t_val in enumerate(sol.t):
    rig = sol.y[0][idx]
    flu = 1.0 - rig
    strss = sol.y[2][idx]
    eff_val = efficiencies[idx]
    print(f"{t_val:7.1f} | {rig:11.4f} | {flu:15.4f} | {strss:11.4f} | {eff_val:19.2f}")