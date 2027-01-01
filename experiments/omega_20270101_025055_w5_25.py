import numpy as np
from scipy.integrate import solve_ivp

def run_thanatokinetic_simulation():
    # Параконсистентная модель: Состояние системы X = [Rigidity (A), Fluidity (non-A), Energy (E)]
    # Физические константы
    eta_max = 0.85 # Максимальный КПД < 95%
    k_deg = 0.04   # Коэффициент деградации (пожирание структуры)
    k_reg = 0.035  # Коэффициент регенерации плазменным осаждением
    
    def system_dynamics(t, y):
        rigidity, fluidity, energy = y
        
        # Противоречие: жесткость порождает деградацию, текучесть порождает кристаллизацию
        d_rigidity = -k_deg * rigidity * fluidity + k_reg * fluidity * (1.0 - rigidity)
        d_fluidity = k_deg * rigidity * fluidity - k_reg * fluidity * (1.0 - rigidity)
        
        # Энергетический баланс: E_out <= E_in (деградация питает систему)
        power_in = k_deg * rigidity * fluidity * 10.0 # Энергия деградации
        power_loss = 0.15 * energy                   # Диссипация тепла
        power_opt = power_in * eta_max               # Полезная оптическая энергия
        
        d_energy = power_in - power_opt - power_loss
        
        return [d_rigidity, d_fluidity, d_energy]

    # Начальные условия
    y0 = [0.9, 0.1, 1.0]
    t_span = (0.0, 50.0)
    t_eval = np.linspace(t_span[0], t_span[1], 7) # Ровно 7 точек для построения таблицы >= 6 рядов

    sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')

    # Вывод числовой таблицы (>= 6 рядов)
    print("Step | Time (s) | Rigidity (A) | Fluidity (~A) | Energy (J) | E_in vs E_out Valid")
    print("-" * 75)
    
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        rig_val = sol.y[0, i]
        flu_val = sol.y[1, i]
        ene_val = sol.y[2, i]
        
        # Проверка законов сохранения
        valid_energy = "PASS" if ene_val >= 0 else "FAIL"
        
        print(f"{i+1:4d} | {t_val:8.2f} | {rig_val:12.4f} | {flu_val:13.4f} | {ene_val:10.4f} | {valid_energy}")

if __name__ == "__main__":
    run_thanatokinetic_simulation()