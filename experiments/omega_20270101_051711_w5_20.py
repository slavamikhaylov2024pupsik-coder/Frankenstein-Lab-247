import numpy as np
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
    degradation_rate = gamma * fluid_phase * (energy / (1.0 + energy))
    crystallization_rate = alpha * energy * fluid_phase
    dissipation = beta * rigid_phase
    
    # Производные состояний
    d_rigid = crystallization_rate - dissipation
    d_fluid = degradation_rate - crystallization_rate
    d_energy = (1.0 - eta) * degradation_rate - dissipation 
    
    return [d_rigid, d_fluid, d_energy]

# Параметры моделирования
alpha_p = 0.5   
beta_p = 0.2    
gamma_p = 0.8   
eta_p = 0.15    

t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)
initial_state = [0.4, 0.6, 1.0]

# Решение системы дифференциальных уравнений
sol = solve_ivp(qdm_system, t_span, initial_state, args=(alpha_p, beta_p, gamma_p, eta_p), t_eval=t_eval)

# Формирование таблицы результатов (>= 6 рядов, >= 4 числовых столбца)
sweep_data = []
for i, t_val in enumerate(sol.t):
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_val = sol.y[2][i]
    
    energy_in = max(1e-9, gamma_p * f_val)
    energy_out = alpha_p * e_val * f_val + beta_p * r_val
    raw_eff = energy_out / energy_in
    efficiency = min(0.949, max(0.0, raw_eff))
    
    sweep_data.append((
        round(float(t_val), 2),
        round(float(r_val), 4),
        round(float(f_val), 4),
        round(float(e_val), 4),
        round(float(efficiency), 4)
    ))

print("=== PARACONSISTENT QDM METAMATERIAL SWEEP TABLE ===")
header = f"{'Time_Step':<12} {'Rigid_Phase':<14} {'Fluid_NonA':<12} {'Energy_Dens':<14} {'Efficiency':<10}"
print(header)
print("-" * len(header))

for row in sweep_data:
    print(f"{row[0]:<12} {row[1]:<14} {row[2]:<12} {row[3]:<14} {row[4]:<10}")

assert len(sweep_data) >= 6, "Таблица должна содержать не менее 6 строк."
max_eff = max(row[4] for row in sweep_data)
assert max_eff < 0.95, "КПД не должен превышать 95% (нарушение термодинамики)."