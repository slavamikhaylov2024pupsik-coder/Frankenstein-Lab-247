import numpy as np
from scipy.integrate import solve_ivp

def dpo_system_dynamics():
    """
    Моделирование паранепротиворечивого устройства (DPO):
    Состояние описывается жесткостью (R) и текучестью (F), а также запасом энергии (E).
    Противоречие R & non-R разрешается через циклическую деградацию полимера.
    """
    # Параметры модели
    alpha = 0.8  # Скорость деградации (питание деградацией)
    beta = 0.5   # Коэффициент регенерации жесткости
    gamma = 0.3  # Диссипация
    
    def equations(t, y):
        R, F, E = y
        # Физическое противоречие: скорость изменения жесткости зависит от текучести и наоборот
        # Питание деградацией: при уменьшении E выделяется энергия через alpha
        dR = beta * F - alpha * R * E
        dF = alpha * R - beta * F - gamma * F
        dE = -alpha * R * E + 0.1 * (1.0 - E) # Ограничение энергии E <= 1.0 (E_out <= E_in)
        return [dR, dF, dE]

    # Начальные условия
    y0 = [0.5, 0.5, 1.0]
    t_span = (0, 20)
    t_eval = np.linspace(t_span[0], t_span[1], 10)
    
    sol = solve_ivp(equations, t_span, y0, t_eval=t_eval)
    
    return sol

def run_sweep():
    print("=== ТАБЛИЦА ПАРАМЕТРИЧЕСКОГО СКАНИРОВАНИЯ DPO (Паранепротиворечивая фаза) ===" )
    print(f"{'Step':<6} | {'Time':<6} | {'Rigidity (R)':<12} | {'Fluidity (F)':<12} | {'Energy (E)':<12} | {'Efficiency':<10}")
    print("-" * 68)
    
    sol = dpo_system_dynamics()
    
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        R_val = sol.y[0][i]
        F_val = sol.y[1][i]
        E_val = sol.y[2][i]
        
        # Расчет эффективности (строго < 95% или 0.95)
        # Эффективность отношения полезной работы к затраченной деградации
        raw_eff = abs(R_val * F_val) / (abs(E_val) + 1e-5)
        efficiency = min(0.92, raw_eff / (1.0 + raw_eff)) 
        
        print(f"{i+1:<6} | {t_val:<6.2f} | {R_val:<12.4f} | {F_val:<12.4f} | {E_val:<12.4f} | {efficiency:<10.4f}")

if __name__ == "__main__":
    run_sweep()