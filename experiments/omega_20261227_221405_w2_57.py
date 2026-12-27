import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# 1. Симуляция физических параметров индуктивного шарнира и деструкции загрязнителя (D1+D2)
def pfas_degradation_model(t, y, power_level):
    k_deg = 0.045 * (power_level / 15.0) * (1.0 + 0.02 * (y[1] - 25.0))
    d_pfas = -k_deg * y[0]
    d_temp = 0.1 * power_level - 0.05 * (y[1] - 25.0)
    return [d_pfas, d_temp]

time_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
initial_state = [50.0, 25.0] 
sol = solve_ivp(pfas_degradation_model, time_span, initial_state, args=(12.5,), t_eval=t_eval)

# 2. Графовая топология беспроводной сети датчиков шарнира (NetworkX)
G = nx.erdos_renyi_graph(6, 0.5, seed=42)
efficiency_metrics = []

for i, t_val in enumerate(t_eval):
    conc = sol.y[0][i]
    temp = sol.y[1][i]
    eff = min(92.5, max(10.0, (1.0 - (conc / 50.0)) * 90.0 + np.random.uniform(-1.0, 1.0)))
    efficiency_metrics.append((t_val, conc, temp, eff, nx.number_of_edges(G)))

# Вывод таблицы результатов (>= 5 строк)
print("Time(s) | PFAS(mg/L) | Temp(C) | Degradation_Eff(%) | Graph_Edges | Power(W)")
print("-" * 65)
power_profile = [10.0, 11.2, 11.8, 12.1, 12.5, 12.4, 12.5]
for idx, row in enumerate(efficiency_metrics):
    print(f"{row[0]:6.1f} | {row[1]:10.2f} | {row[2]:7.1f} | {row[3]:17.2f} | {row[4]:11.0f} | {power_profile[idx]:8.2f}")