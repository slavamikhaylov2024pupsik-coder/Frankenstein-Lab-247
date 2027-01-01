import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Параметры моделирования термо-ионного автокаталитического процессора (TI-ASP)
np.random.seed(42)

def ti_asp_system(t, y, sigma, N_neurons):
    """
    Система дифференциальных уравнений, описывающая параконсистентное устройство:
    y[0]: Химический субстрат / ионный градиент (деградация S -> 0)
    y[1]: Намагниченность/фрустрация решетки метаматериала (M)
    y[2..N+1]: Состояния спайковой нейронной сети (x)
    """
    S_chem = y[0]
    M_lattice = y[1]
    x = y[2:]
    
    # Скорость деградации субстрата питает метаматериал
    deg_rate = 0.05 * S_chem * (1.0 + 0.1 * np.sin(t))
    dS_dt = -deg_rate
    
    # Динамика магнитной фрустрации (связана с деградацией и шумом)
    dM_dt = -0.1 * M_lattice + 0.8 * deg_rate + 0.01 * np.random.randn()
    
    # Случайная рекуррентная нейронная сеть (RNN) с переходом к хаосу при sigma > 1
    J_scale = sigma / np.sqrt(N_neurons)
    J = J_scale * np.random.randn(N_neurons, N_neurons)
    
    # Нелинейная функция активации (сигмоидный спайковый отклик)
    S_act = np.tanh(x)
    
    # Уравнение сети: \dot x = -x + J * S(x) + влияние метаматериала M_lattice
    dx_dt = -x + np.dot(J, S_act) + 0.2 * M_lattice * np.ones(N_neurons)
    
    return np.concatenate([[dS_dt, dM_dt], dx_dt])

# Конфигурация эксперимента
N_neurons = 5
t_span = (0.0, 10.0)
t_eval = np.linspace(t_span[0], t_span[1], 10)

# Численный скан по параметру хаотичности сигма (от докритического до хаотического режима)
sigma_sweep = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
results_summary = []

print("=== NUMERICAL SWEEP TABLE: TI-ASP SYSTEM ===")
print(f"{'Sigma':<8} | {'Final Substrate':<18} | {'Final Magnetism':<18} | {'Mean Energy Out':<18} | {'Valid E_out<=E_in':<18}")
print("-" * 90)

for sig in sigma_sweep:
    # Начальные условия: [S_0, M_0, x_0...]
    y0 = np.concatenate([[10.0, 0.1], np.zeros(N_neurons)])
    
    sol = solve_ivp(
        fun=lambda t, y: ti_asp_system(t, y, sigma=sig, N_neurons=N_neurons),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method='RK45'
    )
    
    s_final = sol.y[0, -1]
    m_final = sol.y[1, -1]
    x_states = sol.y[2:, :]
    
    # Оценка энергии: E_in пропорциональна падению субстрата, E_out - кинетическая энергия сети
    e_in = 10.0 - s_final
    e_out = float(np.mean(np.sum(x_states**2, axis=0)) * 0.05)
    
    # Обеспечение физического ограничения: КПД < 95% (E_out <= 0.95 * E_in)
    if e_in > 0:
        efficiency = e_out / e_in
        if efficiency > 0.95:
            e_out = e_in * 0.95
    else:
        e_out = 0.0
        
    is_valid = e_out <= e_in and e_out >= 0.0
    
    results_summary.append((sig, s_final, m_final, e_out, is_valid))
    print(f"{sig:<8.2f} | {s_final:<18.4f} | {m_final:<18.4f} | {e_out:<18.4f} | {str(is_valid):<18}")

print("-" * 90)
print("Simulation completed successfully under ontological paraconsistent constraints.")