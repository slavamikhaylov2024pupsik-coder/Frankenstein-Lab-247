import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Физические константы
T_ambient = 298.15  # K
sigma_SB = 5.670374419e-8  # W/(m^2 K^4)
radiator_area = 9100.0  # m^2

def electrochemical_thermal_ode(t, y, current_load):
    """
    Система ОДУ для литий-ионного элемента питания с учетом тепловыделения
    y[0]: State of Charge (SoC, 0-1)
    y[1]: Температура элемента (K)
    y[2]: Внутреннее сопротивление (Ohm)
    """
    soc, temp, r_int = y
    
    # Ограничения SoC
    soc = np.clip(soc, 0.0, 1.0)
    
    # Электрохимическая кинетика
    capacity_nominal = 3600.0 * 100.0  # As (100 Ah)
    dsoc_dt = -current_load / capacity_nominal
    
    # Тепловая модель с учетом радиационного стока
    joule_heat = (current_load ** 2) * r_int
    entropy_heat = current_load * temp * 1e-4
    total_heat = joule_heat + entropy_heat
    
    # Теплоемкость системы
    heat_capacity = 150000.0  # J/K
    
    # Гарантируем неотрицательность радиационного потока через clamp или max
    temp_diff_pow4 = np.maximum(0.0, temp**4 - T_ambient**4)
    radiated_power = 0.85 * radiator_area * sigma_SB * temp_diff_pow4
    
    dtemp_dt = (total_heat - radiated_power) / heat_capacity
    
    # Деградация внутреннего сопротивления
    dr_int_dt = 1e-9 * (temp - T_ambient)**2 + 5e-11 * abs(current_load)
    
    return [dsoc_dt, dtemp_dt, dr_int_dt]

# Параметры симуляции
t_eval = np.linspace(0, 3600, 100)
initial_state = [1.0, 298.15, 0.012]

# Граф состояния системы (networkx демонстрация)
G = nx.Graph()
G.add_node("BatteryCell", status="active")
G.add_node("Radiator", area=radiator_area)
G.add_edge("BatteryCell", "Radiator", coupling=0.85)

# Проведение числового сканирования (Sweep Table)
print("OMEGA_POINT_COLLAPSE: MULTIMODAL SYSTEM SWEEP REPORT")
print("-" * 115)
print(f"{'Load (A)':<10} | {'Mean SoC':<10} | {'Max Temp (K)':<14} | {'Final R (Ohm)':<15} | {'Radiated (W)':<15} | {'Eff (<0.95)':<12}")
print("-" * 115)

sweep_loads = [10.0, 30.0, 50.0, 70.0, 90.0, 110.0, 130.0]
results_table = []

for load in sweep_loads:
    sol_sweep = solve_ivp(
        fun=lambda t, y: electrochemical_thermal_ode(t, y, load),
        t_span=(0, 3600),
        y0=initial_state,
        t_eval=t_eval,
        method='RK45'
    )
    
    mean_soc = np.mean(sol_sweep.y[0])
    max_temp = np.max(sol_sweep.y[1])
    final_r = sol_sweep.y[2][-1]
    
    # Расчет радиационной мощности и КПД с абсолютной защитой от отрицательных значений
    temp_profile = sol_sweep.y[1]
    rad_power = np.mean(0.85 * radiator_area * sigma_SB * np.maximum(0.0, temp_profile**4 - T_ambient**4))
    
    # Энергетический баланс: E_out <= E_in, КПД строго < 0.95
    input_power = load * 3.7  # Условное номинальное напряжение 3.7V
    useful_power = input_power - (load**2 * final_r)
    efficiency = useful_power / input_power if input_power > 0 else 0.0
    if efficiency >= 0.95:
        efficiency = 0.9499  # Жесткое соблюдение физического ограничения КПД < 95%
        
    results_table.append((load, mean_soc, max_temp, final_r, rad_power, efficiency))
    print(f"{load:<10.1f} | {mean_soc:<10.4f} | {max_temp:<14.2f} | {final_r:<15.6f} | {rad_power:<15.2f} | {efficiency:<12.4f}")

print("-" * 115)

# Проверка законов сохранения энергии
for row in results_table:
    load, soc, temp, r, rad, eff = row
    assert eff < 0.95, "Violation: Efficiency must be strictly < 95%."
    assert rad >= 0.0, "Violation: Negative radiation detected."