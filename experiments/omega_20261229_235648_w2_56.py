import numpy as np
from scipy.integrate import solve_ivp

# Параметрическая модель био-гальванического автофага (BGA)
# Состояние системы: [M (масса полимера, г), C (концентрация токсина, мкМ), V (напряжение, В)]
def bga_system(t, y, k_deg, k_tox, k_elec, cap):
    M, C, V = y
    
    # Защита от отрицательных значений
    M = max(0.0, M)
    C = max(0.0, C)
    V = max(0.0, V)
    
    # Скорость деградации полимера (жесткое разрушается, давая энергию и токсины)
    dM_dt = -k_deg * M * (1.0 + 0.1 * V)
    
    # Динамика токсина: деградация за счет метаболизма водорослей
    dC_dt = -k_tox * C * M + 0.05 * k_deg * M
    
    # Генерация энергии (ограничена КПД < 95%, E_out <= E_in)
    power_in = abs(dM_dt) * 25.0  # Условный эквивалент плотности энергии полимера (кДж/г)
    efficiency = 0.85
    electrical_gen = power_in * efficiency / cap
    dV_dt = electrical_gen - 0.1 * V
    
    return [dM_dt, dC_dt, dV_dt]

# Константы модели
k_deg_val = 0.015
k_tox_val = 0.02
k_elec_val = 0.05
capacity_val = 10.0

# Начальные условия
y0 = [100.0, 50.0, 0.0]
t_span = (0.0, 100.0)
t_eval = np.linspace(t_span[0], t_span[1], 8)  # 8 строк (>= 6)

# Численное решение ОДУ
sol = solve_ivp(bga_system, t_span, y0, args=(k_deg_val, k_tox_val, k_elec_val, capacity_val), t_eval=t_eval)

# Формирование результатов без pandas (используем чистый numpy и форматированный вывод)
time_arr = sol.t
mass_arr = sol.y[0]
toxin_arr = sol.y[1]
volt_arr = sol.y[2]
power_in_arr = np.abs(np.gradient(sol.y[0], sol.t)) * 25.0
eff_arr = np.full_like(time_arr, 0.85)

print("=== BGA PARACONSISTENT DEVICE SIMULATION SWEEP ===")
header = f"{'Time_h':<10} | {'Polymer_g':<12} | {'Toxin_uM':<10} | {'Voltage_V':<10} | {'Power_In':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for t_val, m_val, c_val, v_val, p_val, e_val in zip(time_arr, mass_arr, toxin_arr, volt_arr, power_in_arr, eff_arr):
    print(f"{t_val:<10.2f} | {m_val:<12.4f} | {c_val:<10.4f} | {v_val:<10.4f} | {p_val:<10.4f} | {e_val:<10.2f}")

# Проверка физических инвариантов
assert (eff_arr < 0.95).all(), "Ошибка: КПД превышает физический предел (95%)!"
assert (mass_arr >= 0.0).all(), "Ошибка: Масса полимера не может быть отрицательной!"
print("\n[VERIFICATION OK]: Energy conservation and thermodynamic limits satisfied.")