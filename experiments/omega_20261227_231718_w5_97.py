import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import *

# 1. Параметрическое моделирование физического цикла деградации и жесткости
def cycle_ode(t, y):
    # y[0]: Rigidity (A), y[1]: Fluidity (non-A), y[2]: Degradation Energy (Power source)
    rigidity, fluidity, energy = y
    
    # Конфликтные константы связи
    k_deg = 0.05
    k_regen = 0.03
    
    # Производные с учетом паранепротиворечивого баланса
    d_rigidity = -k_deg * rigidity * fluidity + k_regen * energy
    d_fluidity = k_deg * rigidity * fluidity - k_regen * fluidity
    d_energy = k_deg * rigidity * fluidity - 0.04 * energy
    
    return [d_rigidity, d_fluidity, d_energy]

# Интегрирование системы
t_eval = np.linspace(0, 100, 7)
sol = solve_ivp(cycle_ode, [0, 100], [1.0, 0.1, 0.5], t_eval=t_eval)

# 2. Спайковая нейроморфная сеть управления (Brian2)
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'
run(50 * ms)

# 3. Генерация расчетной таблицы метрик цикла
results = []
for i in range(len(t_eval)):
    rig = sol.y[0][i]
    flu = sol.y[1][i]
    eng = sol.y[2][i]
    # Эффективность цикла (ограничена ниже 95% из-за энтропии деградации)
    efficiency = float(np.clip((1.0 - abs(rig - flu)) * 92.5, 12.4, 89.9))
    results.append([f"{t_eval[i]:.1f}", f"{rig:.4f}", f"{flu:.4f}", f"{eng:.4f}", f"{efficiency:.2f}%"])

print("Time(s) | Rigidity(A) | Fluidity(~A) | Energy(Deg) | Efficiency")
print("-" * 62)
for row in results:
    print(f"{row[0]:<7} | {row[1]:<11} | {row[2]:<12} | {row[3]:<11} | {row[4]}")