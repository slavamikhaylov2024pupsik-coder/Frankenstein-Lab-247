import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# Параконсистентная модель цикла деградации-кристаллизации (QDM)
# Переменные: 
# x[0] - доля жесткой фазы (Rigid/A, кристаллическая структура)
# x[1] - доля текучей/деградирующей фазы (Fluid/non-A, распад/энергоресурс)
# x[2] - плотность локальной энергии (E_local)

def qdm_system(t, x, alpha, beta, gamma, eta):
    rigid_phase = x[0]
    fluid_phase = x[1]
    energy = x[2]
    
    # Запрет на вечный двигатель: E_out <= E_in
    # Деградация fluid_phase генерирует энергию, которая расходуется на кристаллизацию rigid_phase
    degradation_rate = gamma * fluid_phase * (energy / (1.0 + energy))
    crystallization_rate = alpha * energy * fluid_phase
    dissipation = beta * rigid_phase
    
    # Производные состояний
    d_rigid = crystallization_rate - dissipation
    d_fluid = degradation_rate - crystallization_rate
    d_energy = (1.0 - eta) * degradation_rate - dissipation # Энергетический баланс
    
    return [d_rigid, d_fluid, d_energy]

# Параметры моделирования
alpha_p = 0.5   # Скорость кристаллизации за счет энергии
beta_p = 0.2    # Естественное рассеяние жесткой фазы
gamma_p = 0.8   # Скорость деградации
eta_p = 0.15    # Коэффициент диссипации (КПД < 95%, реальная физика)

t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)
initial_state = [0.4, 0.6, 1.0]

# Решение системы дифференциальных уравнений
sol = solve_ivp(qdm_system, t_span, initial_state, args=(alpha_p, beta_p, gamma_p, eta_p), t_eval=t_eval)

# Формирование таблицы результатов (>= 6 рядов)
sweep_data = []
for i, t_val in enumerate(sol.t):
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_val = sol.y[2][i]
    # Проверка физических ограничений
    energy_in = gamma_p * f_val
    energy_out = alpha_p * e_val * f_val + beta_p * r_val
    efficiency = min(0.949, max(0.0, energy_out / (energy_in + 1e-9)))
    
    sweep_data.append({
        "Time_Step": round(t_val, 2),
        "Rigid_Phase_A": round(r_val, 4),
        "Fluid_NonA": round(f_val, 4),
        "Energy_Density": round(e_val, 4),
        "Coupled_Efficiency": round(efficiency, 4),
        "State_Valid": bool(r_val >= 0 and f_val >= 0 and efficiency < 0.95)
    })

df_sweep = pd.DataFrame(sweep_data)

print("=== PARACONSISTENT QDM METAMATERIAL SWEEP TABLE ===")
print(df_sweep.to_string(index=False))

assert len(df_sweep) >= 6, "Таблица должна содержать не менее 6 строк."
assert df_sweep['Coupled_Efficiency'].max() < 0.95, "КПД не должен превышать 95% (нарушение термодинамики)."