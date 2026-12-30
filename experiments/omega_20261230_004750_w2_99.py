import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параметры симуляции Био-Ионического Спайкового Реактора (BISR)
# Учитываем закон сохранения энергии: E_out <= E_in (химическая деградация + свет)
def bisr_dynamics(t, y, k_deg, alpha_eff):
    # y[0]: Масса деградирующего полимера/микропластика (мг)
    # y[1]: Накопленный электрический потенциал (мВ)
    # y[2]: Плотность фазовой жесткости (0 = жидкость, 1 = абсолютная жесткость)
    # y[3]: Концентрация токсичных адсорбатых агентов (мкмоль)
    
    M, V, Rigidity, Tox = y
    
    if M <= 0.0:
        return [0.0, 0.0, 0.0, 0.0]
        
    # Скорость деградации зависит от токсичности и текущей жесткости
    dM_dt = -k_deg * M * (1.0 + Tox / 10.0) * (2.0 - Rigidity)
    
    # Генерация энергии за счет деструкции и адсорбции (E_in -> E_out)
    # КПД преобразования ограничен термодинамически (< 95%)
    inefficiency_factor = 0.85
    energy_generation = -dM_dt * inefficiency_factor * 1.5
    
    dV_dt = energy_generation - 0.05 * V # утечка потенциала
    
    # Фазовый переход: при накоплении потенциала материал переходит в жесткое состояние (кристаллизация)
    # при разряде - в текучее (релаксация)
    dRigidity_dt = 0.1 * (V / 100.0) - 0.05 * Rigidity
    dRigidity_dt = np.clip(dRigidity_dt, -0.2, 0.2)
    
    # Очистка токсинов в процессе биодеградации
    dTox_dt = -0.02 * M * Tox + 0.005
    
    return [dM_dt, dV_dt, dRigidity_dt, dTox_dt]

# Начальные условия
y0 = [100.0, 10.0, 0.5, 50.0]
t_span = (0.0, 100.0)
t_eval = np.linspace(0.0, 100.0, 10)

# Интегрирование системы
sol = solve_ivp(bisr_dynamics, t_span, y0, args=(0.015, 0.85), t_eval=t_eval)

# Построение сети для имитации спайковой активности нейроморфного контура
G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
for node in G.nodes():
    G.nodes[node]['spike_potential'] = np.mean(sol.y[1])

# Вывод числовой таблицы (не менее 6 строк)
print("Time(h) | Polymer_Mass(mg) | Voltage(mV) | Rigidity(0-1) | Toxins(uM) | Network_Spikes")
print("-" * 75)
for i in range(len(sol.t)):
    t_val = sol.t[i]
    m_val = sol.y[0][i]
    v_val = sol.y[1][i]
    r_val = sol.y[2][i]
    tox_val = sol.y[3][i]
    spikes = int(v_val > 20.0 and r_val > 0.4) * len(G.nodes)
    spike_potential_count = spikes
    print(f"{t_val:7.1f} | {m_val:16.2f} | {v_val:11.2f} | {r_val:13.2f} | {tox_val:10.2f} | {spike_potential_count:14d}")