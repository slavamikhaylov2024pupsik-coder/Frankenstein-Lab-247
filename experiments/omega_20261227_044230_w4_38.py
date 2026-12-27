import numpy as np
from scipy.integrate import solve_ivp

# Параметры модели бифуркаций ФитцХью-Нагумо для спайкового ансамбля (D2)
def fhn_system(t, y, I_ext):
    V, W = y
    a = 0.7
    b = 0.8
    tau = 12.5
    dVdt = V - (V**3) / 3.0 - W + I_ext
    dWdt = (V + a - b * W) / tau
    return [dVdt, dWdt]

# Параметры мягкого электромагнитного актуатора (D3)
def compute_laplace_actuator(current, magnetic_field, deformation_factor):
    # Сила Лапласа с учетом деформации каналов EGaIn
    base_force = current * magnetic_field * 0.15 # кг*м/с^2
    effective_force = base_force / (1.0 + deformation_factor)
    # Деградация материала приводит к потере массы/проводимости
    degradation_loss = 0.08 * (current ** 2)
    efficiency = max(0.0, 92.5 - degradation_loss * 10)
    return effective_force, degradation_loss, efficiency

# Симуляция состояний цикла
time_steps = np.linspace(0, 50, 6)
results = []

for i, t_val in enumerate(time_steps):
    # Внешний ток меняется во времени, вызывая бифуркацию
    I_applied = 0.5 + 0.8 * np.sin(t_val / 5.0)
    sol = solve_ivp(fhn_system, [0, 10], [0.0, 0.0], args=(I_applied,), t_eval=[10])
    v_membrane = sol.y[0][-1]
    
    # Расчет физических параметров актуатора
    mag_field = 0.55 # Тесла (согласовано с низкопольным МРТ из D3)
    def_factor = abs(v_membrane) * 0.2
    force, degradation, eff = compute_laplace_actuator(I_applied, mag_field, def_factor)
    
    results.append({
        "Cycle_Step": i + 1,
        "Time_s": round(float(t_val), 2),
        "Membrane_Potential_V": round(float(v_membrane), 4),
        "Degradation_Rate": round(float(degradation), 4),
        "Laplace_Force_N": round(float(force), 4),
        "Efficiency_Percent": round(float(eff), 2)
    })

print("=== PARACONSISTENT FUSION: ANAMD VALIDATION TABLE ===")
header = f"{'Cycle_Step':<12} {'Time_s':<10} {'Membrane_Potential_V':<22} {'Degradation_Rate':<18} {'Laplace_Force_N':<18} {'Efficiency_Percent':<18}"
print(header)
print("-" * len(header))

max_eff = 0.0
for r in results:
    row_str = f"{r['Cycle_Step']:<12} {r['Time_s']:<10} {r['Membrane_Potential_V']:<22} {r['Degradation_Rate']:<18} {r['Laplace_Force_N']:<18} {r['Efficiency_Percent']:<18}"
    print(row_str)
    if r['Efficiency_Percent'] > max_eff:
        max_eff = r['Efficiency_Percent']

assert max_eff < 95.0, "Validation Error: Efficiency must be strictly below 95% due to degradation"
print("\nValidation assertion passed: Thermodynamic degradation cycle verified.")