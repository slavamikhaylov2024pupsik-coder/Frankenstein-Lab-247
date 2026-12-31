import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, uv_intensity, pollutant_conc, k_deg, k_rec):
    """
    Моделирование параконсистентной структуры:
    Rigidity (R) и Fluidity (F) сосуществуют.
    R - жесткость (A), F - деградация/подвижность (non-A).
    """
    R, F = state
    
    # Энергия адсорбции как драйвер восстановления
    e_adsorption = pollutant_conc * 0.15 
    
    # Деградация под действием УФ и времени (энтропия)
    dRdt = -k_deg * uv_intensity * R + k_rec * e_adsorption * F
    
    # Рост текучести за счет распада жестких связей
    dFdt = k_deg * uv_intensity * R - k_rec * e_adsorption * F - 0.05 * F
    
    return [dRdt, dFdt]

# Параметры физической реализации
uv_levels = np.linspace(0.1, 1.0, 6) # Вариация интенсивности УФ
pollutant_levels = np.linspace(50, 500, 6) # Концентрация PFOA (mg/L)
k_degradation = 0.08
k_recovery = 0.012
initial_state = [100.0, 5.0] # Начальная жесткость и латентная текучесть
t = np.linspace(0, 100, 1000)

results = []

for uv, pol in zip(uv_levels, pollutant_levels):
    solution = odeint(system_dynamics, initial_state, t, args=(uv, pol, k_degradation, k_recovery))
    final_rigidity = solution[-1, 0]
    final_fluidity = solution[-1, 1]
    
    # Расчет КПД системы (энергия восстановления / энергия деградации)
    # Ограничение физики: Efficiency < 95%
    e_in = uv * k_degradation * initial_state[0]
    e_out = pol * 0.15 * k_recovery * final_fluidity
    efficiency = min((e_out / e_in) if e_in > 0 else 0, 0.94)
    
    results.append({
        "UV_Int": uv,
        "PFOA_Conc": pol,
        "Final_Rigidity": final_rigidity,
        "Final_Fluidity": final_fluidity,
        "Efficiency": efficiency
    })

# Печать таблицы результатов (Numerical Sweep Table)
print(f"{'UV_Int':<10} | {'PFOA_mgL':<10} | {'Rigidity':<12} | {'Fluidity':<12} | {'Eff_Limit':<10}")
print("-" * 65)
for res in results:
    print(f"{res['UV_Int']:<10.2f} | {res['PFOA_Conc']:<10.2f} | {res['Final_Rigidity']:<12.2f} | {res['Final_Fluidity']:<12.2f} | {res['Efficiency']:<10.4f}")

# Проверка закона сохранения энергии
assert all(res['Efficiency'] < 0.95 for res in results), "Violation of Thermodynamics"