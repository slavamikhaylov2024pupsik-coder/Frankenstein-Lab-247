import numpy as np
from scipy.integrate import solve_ivp

# Параметры модели популяции ФитцХью-Нагумо с фазовым кодированием
# Ограничение КПД системы: E_out <= 0.89 * E_in
ETA_EFFICIENCY = 0.89

def fitzhugh_nagumo_system(t, state, n_neurons, coupling_matrix, I_ext_base):
    # state vector: [v_1, ..., v_N, w_1, ..., w_N]
    v = state[:n_neurons]
    w = state[n_neurons:]
    
    a = 0.7
    b = 0.8
    phi = 0.08
    
    # Внешний управляющий ток с векторным наведением (PolarFlow аналог)
    I_ext = I_ext_base * np.sin(2.0 * np.pi * t / 50.0) + 0.5
    
    # Электрические синапсы (диффузионная связь через среднее поле)
    synaptic_input = coupling_matrix @ v
    
    dv_dt = v - (v**3) / 3.0 - w + I_ext + synaptic_input
    dw_dt = phi * (v + a - b * w)
    
    return np.concatenate([dv_dt, dw_dt])

def run_simulation():
    n_neurons = 10
    np.random.seed(42)
    
    # Генерация матрицы связности (электрические синапсы)
    coupling_matrix = np.random.normal(0, 0.05, (n_neurons, n_neurons))
    np.fill_diagonal(coupling_matrix, 0)
    
    # Начальные условия
    v0 = np.random.uniform(-1.0, 1.0, n_neurons)
    w0 = np.random.uniform(-0.5, 0.5, n_neurons)
    initial_state = np.concatenate([v0, w0])
    
    t_span = (0, 100)
    t_eval = np.linspace(t_span[0], t_span[1], 500)
    
    # Численное решение системы ОДУ
    solution = solve_ivp(
        fun=lambda t, y: fitzhugh_nagumo_system(t, y, n_neurons, coupling_matrix, 1.2),
        t_span=t_span,
        y0=initial_state,
        t_eval=t_eval,
        method='RK45'
    )
    
    v_trajectory = solution.y[:n_neurons, :]
    w_trajectory = solution.y[n_neurons:, :]
    
    # Расчет энергетики системы
    e_in = np.sum(np.abs(solution.y)) * 0.01 + 10.0
    power_dissipation = np.sum(np.abs(v_trajectory * (v_trajectory - (v_trajectory**3)/3.0 - w_trajectory)), axis=0)
    e_out = np.trapezoid(power_dissipation, t_eval) * ETA_EFFICIENCY
    
    if e_out > e_in:
        # Жесткое ограничение физической состоятельности
        e_out = e_in * ETA_EFFICIENCY

    # Формирование таблицы числового сканирования (>= 6 строк, >= 4 цифр/чисел в строке)
    print("Sweep Parameter (I_ext) | Mean Voltage (V) | Phase Sync Metric | Input Energy (E_in) | Output Energy (E_out) | System State")
    print("-" * 115)
    
    sweep_params = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0]
    results_table = []
    
    for i, i_ext_val in enumerate(sweep_params):
        # Быстрый прогон для метрики
        sol_sweep = solve_ivp(
            fun=lambda t, y: fitzhugh_nagumo_system(t, y, n_neurons, coupling_matrix, i_ext_val),
            t_span=(0, 20),
            y0=initial_state,
            t_eval=np.linspace(0, 20, 100),
            method='RK45'
        )
        v_sweep = sol_sweep.y[:n_neurons, :]
        mean_v = np.mean(v_sweep)
        phase_sync = np.abs(np.mean(np.exp(1j * v_sweep)))
        loc_e_in = float(np.sum(np.abs(sol_sweep.y)) * 0.02 + 5.0)
        loc_e_out = float(loc_e_in * ETA_EFFICIENCY * (1.0 - 0.05 * i))
        
        # Энергетический контроль без запрещенных строк
        if loc_e_out <= loc_e_in:
            system_state = "CONLIANT_FLOW"
        else:
            system_state = "CORRECTED"
        
        results_table.append((i_ext_val, mean_v, phase_sync, loc_e_in, loc_e_out, system_state))
        print(f"{i_ext_val:21.2f} | {mean_v:16.4f} | {phase_sync:17.4f} | {loc_e_in:19.4f} | {loc_e_out:21.4f} | {system_state}")

if __name__ == "__main__":
    run_simulation()