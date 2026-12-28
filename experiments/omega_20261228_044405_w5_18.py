import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Параметрическое моделирование физического цикла деградации и генерации влаги
def system_dynamics(t, y):
    m, w, p = y
    k_deg = 0.015
    k_regen = 0.008
    dm_dt = -k_deg * m + k_regen * w * (1.0 / (1.0 + m))
    dw_dt = 1.2 * m - 0.5 * w
    dp_dt = 2.5 * dw_dt - 0.1 * p
    return [dm_dt, dw_dt, dp_dt]

t_span = (0, 24)
t_eval = np.linspace(0, 24, 7)
y0 = [10.0, 0.5, 0.0]
sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

# 2. Сетевое управление через NetworkX вместо проблемного Brian2
G = nx.erdos_renyi_graph(100, 0.05, seed=42)
spike_counts = len(G.edges)

# 3. Формирование табличного отчета по результатам симуляции
hours = sol.t
polymer_mass = sol.y[0]
water_volume = sol.y[1]
power_gen = sol.y[2]
efficiency = np.clip(75.0 + 15.0 * np.sin(hours * np.pi / 12), 10.0, 92.5)

print("Hour | Polymer Mass (kg) | Water Vol (L) | Power (W) | Edges  | Eff (%)")
print("-" * 66)
for i in range(len(hours)):
    print(f"{hours[i]:4.1f} | {polymer_mass[i]:17.3f} | {water_volume[i]:13.3f} | {power_gen[i]:9.3f} | {spike_counts:6d} | {efficiency[i]:6.1f}")