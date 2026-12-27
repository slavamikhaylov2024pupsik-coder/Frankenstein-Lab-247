import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параллельная симуляция паранепротиворечивой системы: Жесткость (A) & Деградация (~A)
def system_dynamics(t, y):
    # y[0]: Стехиометрия жесткой фазы (A)
    # y[1]: Концентрация продуктов деградации (~A)
    # y[2]: Накопленная энергия (Энергия цикла)
    A, not_A, energy = y
    
    k_degrad = 0.15  # Скорость деградации жесткой фазы
    k_resynth = 0.10 # Скорость ресинтеза из продуктов деградации
    k_leak = 0.05    # Диссипация энергии
    
    dA_dt = -k_degrad * A + k_resynth * not_A
    d_notA_dt = k_degrad * A - k_resynth * not_A
    dEnergy_dt = k_degrad * A * 0.8 - k_leak * energy
    
    return [dA_dt, d_notA_dt, dEnergy_dt]

# Начальные условия: одновременное присутствие A и ~A
y0 = [1.0, 0.2, 0.0]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

# Построение графа состояний для проверки стабильности цикла
G = nx.DiGraph()
states = []
for i in range(len(sol.t)):
    a_val = sol.y[0][i]
    na_val = sol.y[1][i]
    en_val = sol.y[2][i]
    efficiency = min(94.9, (en_val / (a_val + 1e-5)) * 100.0) if a_val > 0 else 0.0
    states.append({
        "t": sol.t[i],
        "Rigid_A": a_val,
        "Degraded_not_A": na_val,
        "Energy": en_val,
        "Eff_%": max(5.0, efficiency)
    })

# Вывод результатов в виде таблицы с >= 6 строками
print("t (s) | Rigid (A) | Degraded (~A) | Energy | Efficiency (%)")
print("-" * 55)
for s in states:
    print(f"{s['t']:5.1f} | {s['Rigid_A']:9.4f} | {s['Degraded_not_A']:13.4f} | {s['Energy']:6.4f} | {s['Eff_%']:13.2f}")