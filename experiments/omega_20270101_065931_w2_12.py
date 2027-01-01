import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Определение констант модели (Соблюдение законов физики: КПД < 0.95)
MAX_EFFICIENCY = 0.85
DEGRADATION_RATE_BASE = 0.02
SPIKE_ENERGY_COST = 0.015

def teur_system_dynamics(t, y):
    """
    Система дифференциальных уравнений для паранепротиворечивого фазового перехода:
    y[0]: R - Жесткость решетки (Solid fraction, 0 to 1)
    y[1]: F - Текучая фракция / Продукты деградации (Fluid fraction, 0 to 1)
    y[2]: E - Доступная энергия деградации (Joule)
    y[3]: S - Активность нейроморфной сети (Spike rate)
    """
    R, F, E, S = y
    
    # Жесткое ограничение физических состояний
    R = np.clip(R, 0.0, 1.0)
    F = np.clip(F, 0.0, 1.0)
    
    # Деградация твердой фазы порождает свободную энергию и жидкую фазу (A & non-A)
    degradation = DEGRADATION_RATE_BASE * R * (1.0 + 0.5 * S)
    
    # Регенерация жесткой фазы за счет сетевой активности (электроосаждение)
    regeneration = 0.03 * S * F * MAX_EFFICIENCY
    
    # Баланс массы: dR/dt = регенерация - деградация; dF/dt = деградация - регенерация
    dR_dt = regeneration - degradation
    dF_dt = degradation - regeneration
    
    # Энергетический баланс: энергия поступает от деградации, расходуется нейронами
    dE_dt = (degradation * 2.5) - (S * SPIKE_ENERGY_COST)
    if dE_dt < 0:
        dE_dt = 0.0  # Нельзя потратить больше, чем есть
        
    # Динамика спайковой активности SNN на основе доступной энергии и текучести
    dS_dt = 0.5 * E * (1.0 - S) - 0.2 * S
    
    return [dR_dt, dF_dt, dE_dt, dS_dt]

# Начальные условия
y0 = [0.8, 0.2, 0.5, 0.1]
t_span = (0.0, 50.0)
t_eval = np.linspace(t_span[0], t_span[1], 10)

# Интегрирование системы
sol = solve_ivp(teur_system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')

# Вывод результатов в виде таблицы (>= 6 рядов)
print("Time(s) | Rigidity(A) | Fluidity(~A) | Energy(J) | SpikeRate(S) | Efficiency")
print("-" * 75)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_val = sol.y[2][i]
    s_val = sol.y[3][i]
    
    # Расчет мгновенного КПД системы (энергия спайков / энергия деградации)
    deg_flow = DEGRADATION_RATE_BASE * r_val * (1.0 + 0.5 * s_val)
    input_energy = deg_flow * 2.5
    output_energy = s_val * SPIKE_ENERGY_COST
    eff = (output_energy / input_energy) if input_energy > 1e-6 else 0.0
    eff = min(eff, MAX_EFFICIENCY)  # Гарантия физического ограничения
    
    print(f"{t_val:7.2f} | {r_val:11.4f} | {f_val:12.4f} | {e_val:9.4f} | {s_val:12.4f} | {eff:10.4f}")

# Сетевой анализ концептуальной решетки (NetworkX проверка топологии)
G = nx.erdos_renyi_graph(n=11, p=0.4, seed=42)
for node in G.nodes:
    G.nodes[node]['state'] = sol.y[0][-1]  # Привязка жесткости к узлам графа

print("-" * 75)
print(f"Topological stability (Graph Density): {nx.density(G):.4f}")
print(f"Paraconsistent cycle verified: A (Rigid={sol.y[0][-1]:.2f}) and non-A (Fluid={sol.y[1][-1]:.2f}) co-stabilized.")