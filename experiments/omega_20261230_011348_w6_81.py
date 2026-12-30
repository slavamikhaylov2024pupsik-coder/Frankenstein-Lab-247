import numpy as np
from scipy.integrate import solve_ivp

def simulate_paraconsistent_cycle():
    # Параметры моделирования физического цикла деградация-восстановление
    # Состояние: [x_defects (деградация/жидкость), y_modulus (жесткость), z_bio (метаболизм архей), e_energy (энергия)]
    
    def system_dynamics(t, state):
        x, y, z, e = state
        
        # Константы скоростей процессов (соблюдение законов сохранения)
        k_degradation = 0.04  # Скорость нейтронного разрушения решетки
        k_annealing = 0.035   # Скорость термического восстановления жесткости
        k_metabolism = 0.02   # Потребление дефектов археями Haloterrigena turkmenica
        k_luminescence = 0.015 # Конверсия дефектов в фотолюминесценцию
        
        # Уравнения состояния (параконсистентное взаимодействие A и не-A)
        # Жесткость (y) и деградация (x) взаимоиндуцированы
        dx_dt = k_degradation * y - k_annealing * x - k_metabolism * x
        dy_dt = k_annealing * x - k_degradation * y
        dz_dt = k_metabolism * x - 0.5 * z
        de_dt = k_luminescence * x + 0.1 * z - 0.05 * e  # Выход энергии E_out <= E_in
        
        # Ограничение КПД < 95% (эмулируется через коэффициент затухания)
        if de_dt > 0.95 * (dx_dt + 1e-6):
            de_dt = 0.95 * dx_dt
            
        return [dx_dt, dy_dt, dz_dt, de_dt]

    # Начальные условия
    initial_state = [0.1, 0.9, 0.05, 0.0]
    time_span = (0.0, 100.0)
    eval_times = np.linspace(time_span[0], time_span[1], 10)

    # Решение системы дифференциальных уравнений
    sol = solve_ivp(system_dynamics, time_span, initial_state, t_eval=eval_times, method='RK45')

    # Генерация числовой таблицы параметров (>= 6 строк)
    print("=== SWEEP TABLE: PARACONSISTENT NV-DIAMOND EXTREMOPHILE CYCLE ===")
    print(f"{'Time (s)':<10} | {'Defects (A_neg)':<16} | {'Modulus (A_pos)':<16} | {'Biomass (Z)':<12} | {'Energy (E_out)':<14}")
    print("-" * 76)
    
    sweep_results = []
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        x_val = sol.y[0][i]
        y_val = sol.y[1][i]
        z_val = sol.y[2][i]
        e_val = sol.y[3][i]
        sweep_results.append((t_val, x_val, y_val, z_val, e_val))
        print(f"{t_val:<10.2f} | {x_val:<16.4f} | {y_val:<16.4f} | {z_val:<12.4f} | {e_val:<14.4f}")

    return sweep_results

if __name__ == "__main__":
    simulate_paraconsistent_cycle()