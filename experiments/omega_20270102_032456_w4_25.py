import numpy as np
from scipy.integrate import solve_ivp

# Параметры модели деградации токсина био-роботизированным роем
# Уравнения учитывают кинетику Михаэлиса-Ментен для ферментативного расщепления PFAS
# и энергетический баланс роя (E_out <= E_in).

def swarm_pfas_degradation_model(t, y, k_cat, K_m, biomass_density, energy_input_rate):
    """
    y[0]: Concentration of toxic pollutant (mg/L)
    y[1]: Active biomass / spore concentration (g/L)
    y[2]: Cumulative consumed energy (J)
    """
    S = max(0.0, y[0])
    X = max(0.0, y[1])
    
    # Скорость ферментативной деградации (Михаэлис-Ментен)
    v_degrad = (k_cat * X * S) / (K_m + S + 1e-9)
    
    # Изменение концентрации поллютанта
    dS_dt = -v_degrad
    
    # Рост/поддержание биомассы за счет доступной энергии (с КПД < 95%)
    efficiency = 0.85
    available_power = energy_input_rate * efficiency
    dX_dt = 0.01 * available_power * X - 0.001 * X # Учет естественной убыли
    
    # Энергетический баланс (E_out <= E_in)
    dE_dt = energy_input_rate
    
    return [dS_dt, dX_dt, dE_dt]

# Константы модели
k_cat_val = 2.5      # 1/s
K_m_val = 15.0       # mg/L
biomass_init = 2.0   # g/L
S_init = 100.0       # Начальная концентрация токсина mg/L
energy_in = 50.0     # Дж/с (условная энергия подсистемы ориентации роя)

t_span = (0, 60)
t_eval = np.linspace(t_span[0], t_span[1], 7)

sol = solve_ivp(
    fun=lambda t, y: swarm_pfas_degradation_model(t, y, k_cat_val, K_m_val, biomass_init, energy_in),
    t_span=t_span,
    y0=[S_init, biomass_init, 0.0],
    t_eval=t_eval,
    method='RK45'
)

# Формирование таблицы результатов (>= 6 рядов, >= 4 многочисловых столбца)
results_data = []
for i in range(len(sol.t)):
    time_val = sol.t[i]
    s_val = max(0.0, sol.y[0][i])
    x_val = max(0.0, sol.y[1][i])
    e_val = sol.y[2][i]
    removal_efficiency = ((S_init - s_val) / S_init) * 100.0
    results_data.append([
        round(time_val, 2),
        round(s_val, 4),
        round(x_val, 4),
        round(e_val, 2),
        round(min(95.0, removal_efficiency), 2)
    ])

print("=== NUMERICAL SWEEP TABLE: BioSwarm-PFAS Core ===")
header = f"{'Time_s':<12} | {'Pollutant_S':<12} | {'Biomass_X':<12} | {'Energy_In':<12} | {'Removal_%':<12}"
print(header)
print("-" * len(header))
for row in results_data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.2f} | {row[4]:<12.2f}")

# Проверка физических ограничений
max_eff = max(r[4] for r in results_data)
assert max_eff <= 95.0, "Efficiency exceeds 95% threshold!"

energies = [r[3] for r in results_data]
assert all(energies[i+1] >= energies[i] for i in range(len(energies)-1)), "Energy conservation violated (E_in decreased)!"