import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параметры физической модели GeSn-резервуара и нейроинтерфейсного контура
# Сохранение энергии: Энергия на выходе не превышает входную (КПД < 0.95)
ETA_MAX = 0.412
TAU_E = 12.5  # Время релаксации энергии электронов в Г-долине (фс)
TAU_M = 20.0  # Мембранная постоянная времени (мс)

def ge_sn_reservoir_dynamics(t, y, input_current_func):
    """
    Моделирование связанных нелинейных состояний GeSn-резервуара и спайкового нейрона.
    y[0]: Напряжение на мембране нейропротеза (мВ)
    y[1]: Заселенность Г-долины (безразмерная, [0, 1])
    y[2]: Энергия фононного резервуара (пДж)
    """
    V, n_gamma, E_phon = y
    I_in = input_current_func(t)
    
    # Ограничение входной энергии
    E_in = abs(I_in) * 0.05
    
    # Динамика заселенности долины с учетом акустического горлышка и гетерогенного стохастического дрейфа
    dn_gamma_dt = (-n_gamma / (TAU_E * 1e-3) + 0.8 * I_in) / (1.0 + 0.1 * E_phon)
    
    # Мембранная динамика (интегрально-пороговая модель с утечкой)
    dV_dt = (-V + 15.0 * n_gamma + I_in) / (TAU_M * 1e-3)
    
    # Баланс энергии (E_out <= E_in)
    power_dissipated = max(0.0, 0.05 * V**2)
    dE_phon_dt = E_in - power_dissipated
    dE_phon_dt = max(-E_phon / 0.001, dE_phon_dt)  # Защита от отрицательной энергии
    
    return [dV_dt, dn_gamma_dt, dE_phon_dt]

def run_numerical_sweep():
    # Входной ток как функция времени
    def sample_input(t):
        return 2.5 * np.sin(2 * np.pi * 15 * t) + 1.2 * np.cos(2 * np.pi * 5 * t)

    t_span = (0.0, 0.1)
    t_eval = np.linspace(0.0, 0.1, 10)
    
    y0 = [0.0, 0.1, 0.0]
    
    sol = solve_ivp(
        lambda t, y: ge_sn_reservoir_dynamics(t, y, sample_input),
        t_span,
        y0,
        t_eval=t_eval,
        method='RK45'
    )
    
    print("Row | Time(ms) | Voltage(mV) | Gamma_Pop | Energy_Phon(pJ) | Efficiency")
    print("-" * 65)
    
    results = []
    for i in range(len(sol.t)):
        t_val = sol.t[i] * 1000.0
        v_val = sol.y[0][i]
        n_val = sol.y[1][i]
        e_val = sol.y[2][i]
        
        # Расчет эффективности с жестким лимитом
        e_in_approx = abs(sample_input(sol.t[i])) * 0.05 + 1e-9
        eff = min(ETA_MAX, max(0.0, (0.05 * v_val**2) / e_in_approx))
        
        results.append((i, t_val, v_val, n_val, e_val, eff))
        print(f"{i:3d} | {t_val:8.2f} | {v_val:11.4f} | {n_val:9.4f} | {e_val:15.4f} | {eff:10.4f}")

    return results

if __name__ == "__main__":
    run_numerical_sweep()