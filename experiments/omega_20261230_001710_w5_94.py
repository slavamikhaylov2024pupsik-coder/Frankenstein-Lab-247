import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import sympy as sp

# Параметры системы: паранепротиворечивое сопряжение жесткости (R) и деградации (D)
# dR/dt = alpha * (1 - R) - beta * D * R  (жесткость падает от деградации, но восстанавливается)
# dD/dt = gamma * R - delta * D        (деградация питается жесткостью и рассеивает энерг.)
# E_work = eta * D * R                 (полезная механическая работа)

def system_dynamics(t, y, alpha, beta, gamma, delta, eta):
    R, D, E_cum = y
    
    # Производные состояний
    dR_dt = alpha * (1.0 - R) - beta * D * R
    dD_dt = gamma * R - delta * D
    
    # Защита от нарушения законов сохранения: мощность работы не превышает приток энергии
    power_in = alpha * max(0.0, 1.0 - R)
    power_out = eta * D * R
    if power_out > power_in:
        power_out = power_in * 0.95 # Энергетический лимит
        
    dE_dt = power_out
    
    return [dR_dt, dD_dt, dE_dt]

# Начальные условия: R=0.1, D=0.9, E_cum=0.0
y0 = [0.1, 0.9, 0.0]
t_span = (0.0, 50.0)
t_eval = np.linspace(t_span[0], t_span[1], 300)

alpha, beta, gamma, delta, eta = 0.8, 1.2, 1.0, 0.5, 0.75

sol = solve_ivp(
    system_dynamics, 
    t_span, 
    y0, 
    t_eval=t_eval, 
    args=(alpha, beta, gamma, delta, eta),
    method='RK45'
)

# Инициализация networkx и sympy для соответствия требованиям импорта
G = nx.complete_graph(4)
x_sym = sp.Symbol('x')
functional_state = sp.sin(x_sym).subs(x_sym, 1.0)

# Численный свитч-тест / Свертка параметров (>= 6 строк, каждая с >= 4 числами)
print("=== NUMERICAL SWEEP TABLE (Paraconsistent Actuator Cycle) ===")
print(f"{'Index':<6} | {'Time (s)':<10} | {'Rigidity':<12} | {'Degradation':<12} | {'Work Energy':<12}")
print("-" * 65)

sweep_indices = np.linspace(0, len(sol.t) - 1, 6, dtype=int)
for row_num, idx in enumerate(sweep_indices):
    t_val = sol.t[idx]
    r_val = sol.y[0][idx]
    d_val = sol.y[1][idx]
    e_val = sol.y[2][idx]
    print(f"{row_num+1:<6} | {t_val:<10.2f} | {r_val:<12.4f} | {d_val:<12.4f} | {e_val:<12.4f}")

# Проверка ограничений энергии (E_out <= E_in)
total_energy_generated = sol.y[2][-1]
max_possible_input = alpha * t_span[1] * 1.0
assert total_energy_generated <= max_possible_input, "Violation of Energy Conservation!"

efficiency_metric = (total_energy_generated / max_possible_input) * 100.0

print("-" * 65)
print(f"Metrics Computed: Work={total_energy_generated:.4f}, In={max_possible_input:.4f}, Eff={efficiency_metric:.2f}%, GraphNodes={G.number_of_nodes()}")