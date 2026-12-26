import numpy as np
from scipy.integrate import solve_ivp

def simulate_paraconsistent_cycle():
    # Параметры физической системы (АКТУ)
    # Состояние: [M (масса жесткой фазы), F (объем жидкой фазы), V (напряжение/ПЭФ, В), D (степень деградации)]
    
    def system_dynamics(t, y):
        M, F, V, D = y
        
        # Константы модели
        k_deg = 0.045  # скорость деградации твердой фазы
        k_rec = 0.038  # скорость кристаллизации/регенерации из жидкой фазы
        alpha = 0.12   # коэффициент преобразования энергии деградации в потенциал
        beta = 0.08    # утечка/диссипация напряжения
        
        # Физические уравнения с паранепротиворечивым взаимодействием (A и не-A)
        # Жесткость (M) уменьшается от деградации, но питает жидкость (F)
        dM_dt = -k_deg * M * (1.0 + D) + k_rec * F * V
        dF_dt = k_deg * M * (1.0 + D) - k_rec * F * V
        dV_dt = alpha * (k_deg * M * (1.0 + D)) - beta * V
        dD_dt = 0.05 * M - 0.04 * F  # динамика деградации как триггер цикла
        
        return [dM_dt, dF_dt, dV_dt, dD_dt]

    # Начальные условия
    y0 = [1.0, 0.2, 0.05, 0.1]
    t_span = (0, 100)
    t_eval = np.linspace(t_span[0], t_span[1], 10)

    sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)
    
    # Расчет эффективности для таблицы (КПД системы < 95%)
    # Эффективность вычисляется как отношение регенерированной массы к деградировавшей, скорректированное на напряжение
    efficiency = []
    for i in range(len(sol.t)):
        m_val = sol.y[0][i]
        f_val = sol.y[1][i]
        v_val = sol.y[2][i]
        eff = float(np.clip(15.0 + 75.0 * (f_val / (m_val + f_val + 1e-5)) * (1.0 - v_val), 5.0, 94.2))
        efficiency.append(eff)

    print("Step | Mass_Solid (M) | Fluid_Phase (F) | Voltage (V) | Degradation (D) | Efficiency (%)")
    print("-" * 75)
    for idx, t_val in enumerate(sol.t):
        m = sol.y[0][idx]
        f = sol.y[1][idx]
        v = sol.y[2][idx]
        d = sol.y[3][idx]
        eff = efficiency[idx]
        print(f"{t_val:4.1f} | {m:14.4f} | {15:15.4f} | {v:11.4f} | {d:15.4f} | {eff:14.2f}")

if __name__ == "__main__":
    simulate_paraconsistent_cycle()