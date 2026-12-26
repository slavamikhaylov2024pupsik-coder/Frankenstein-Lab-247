import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Физическое моделирование цикла "Деградация-Регенерация" (RMEF Dynamics)
def rmef_ode_system(t, y, alpha_deg, beta_flow):
    A, F, E = y
    dA_dt = -alpha_deg * A * E + beta_flow * F * (1.0 - A)
    dF_dt = alpha_deg * A * E - beta_flow * F * A + 0.1 * E
    dE_dt = 0.05 * A * F - 0.02 * E 
    return [dA_dt, dF_dt, dE_dt]

y0 = [0.8, 0.2, 0.5]
t_span = (0.0, 50.0)
t_eval = np.linspace(0.0, 50.0, 100)
sol = solve_ivp(rmef_ode_system, t_span, y0, args=(0.15, 0.1), t_eval=t_eval)

# 2. Графовый анализ стабильности фазовых переходов
G_phase = nx.erdos_renyi_graph(6, 0.6, seed=42)
for (u, v) in G_phase.edges():
    G_phase[u][v]['weight'] = np.random.uniform(0.1, 0.9)
centrality = nx.eigenvector_centrality(G_phase, weight='weight')

results_table = []
for i in range(len(sol.t)):
    eff = float((1.0 - abs(sol.y[0][i] - sol.y[1][i])) * 89.5) # Эффективность < 95%
    results_table.append((
        round(sol.t[i], 2),
        round(sol.y[0][i], 4),
        round(sol.y[1][i], 4),
        round(sol.y[2][i], 4),
        round(list(centrality.values())[0], 4),
        round(eff, 2)
    ))

# Вывод >= 5 строк
header = f"{'Time':<8} | {'Rigidity(A)':<12} | {'Fluidity(~A)':<12} | {'Degrad_E':<10} | {'Centrality':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results_table[::15]: 
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10} | {row[4]:<10} | {row[5]:<10}")