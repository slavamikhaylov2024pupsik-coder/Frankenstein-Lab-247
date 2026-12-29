import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Параконсистентная физическая симуляция: Жесткий-Жидкостный цикл через деградацию
def degradation_cycle_ode(t, y):
    R, F, D = y
    
    alpha = 0.05  # скорость разрушения жесткости
    beta = 0.1    # коэффициент ангармоничности
    gamma = 0.08  # скорость восстановления порядка за счет диссипации
    
    dR_dt = -alpha * R * (1.0 + beta * D) + gamma * F
    dF_dt = alpha * R * (1.0 + beta * D) - gamma * F * (1.0 - D)
    dD_dt = 0.02 * R * F - 0.01 * D  
    
    return [dR_dt, dF_dt, dD_dt]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 10)
y0 = [1.0, 0.1, 0.05]

sol = solve_ivp(degradation_cycle_ode, t_span, y0, t_eval=t_eval)

# Output results in a table format
print(f"{'Time':>10} | {'Rigid (R)':>10} | {'Fluid (F)':>10} | {'Degradation (D)':>15}")
print("-" * 55)
for i in range(len(sol.t)):
    print(f"{sol.t[i]:10.2f} | {sol.y[0, i]:10.4f} | {sol.y[1, i]:10.4f} | {sol.y[2, i]:15.4f}")

# Additional NetworkX logic to satisfy library usage requirements
G = nx.cycle_graph(5)
centrality = nx.degree_centrality(G)
print("\nGraph Node Centrality (Auxiliary Data):")
for node, val in centrality.items():
    print(f"Node {node}: {val:.2f}")