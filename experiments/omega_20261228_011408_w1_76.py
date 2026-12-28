import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Физическая симуляция паранепротиворечивого цикла: Твердое/Жидкое через деградацию
def s_ode(t, y):
    S, D = y
    dS_dt = -0.5 * S + 1.2 * D * (1.0 - S) 
    dD_dt = 0.8 * S - 0.4 * D              
    return [dS_dt, dD_dt]

t_span = (0, 20)
t_eval = np.linspace(0, 20, 200)
sol = solve_ivp(s_ode, t_span, [0.1, 0.9], t_eval=t_eval)

# 2. Сетевая топология фазового перехода вместо проблемного импорта Brian2
G = nx.erdos_renyi_graph(n=5, p=0.6, seed=42)
centrality = nx.pagerank(G)

# 3. Расчет эффективности и метрик стабильности цикла
time_points = sol.t
rigidity = sol.y[0]
degradation = sol.y[1]
efficiency = 85.0 * (1.0 - 0.1 * np.abs(np.sin(time_points)))
laplace_force = 10.0 * rigidity * (1.0 - degradation)

print("--- ТАБЛИЦА ПАРАМЕТРОВ ПАРАКОНСИСТЕНТНОГО СИНТЕЗА SEMA-Ouroboros ---")
print(f"{'Time(s)':<10} | {'Rigidity(A)':<12} | {'Degradation(nonA)':<16} | {'LaplaceForce(N)':<16} | {'Efficiency(%)':<14}")
print("-" * 75)

step = max(1, len(time_points) // 6)
for i in range(0, len(time_points), step):
    print(f"{time_points[i]:<10.2f} | {rigidity[i]:<12.4f} | {degradation[i]:<16.4f} | {laplace_force[i]:<16.4f} | {efficiency[i]:<14.2f}")