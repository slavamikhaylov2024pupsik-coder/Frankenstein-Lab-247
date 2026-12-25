import numpy as np
from scipy.integrate import odeint

def simulate_thermal_morphology(t):
    # Коэффициенты теплового расширения (CTE) для биметаллической пластины
    # имитирующей открытие листа Cheiridopsis
    cte_a = 1.2e-6
    cte_b = 8.5e-6
    delta_temp = 500.0 * (1 - np.exp(-0.05 * t))  # Нагрев до 500К
    
    # Расчет кривизны пластины (к = (alpha2 - alpha1) * deltaT / thickness)
    thickness = 0.002
    curvature = (cte_b - cte_a) * delta_temp / thickness
    
    # Эффективность системы (энергия формы vs тепловая энергия)
    # Ограничено термодинамикой < 95%
    efficiency = 0.82
    mechanical_work = curvature * 0.95 * efficiency
    
    return curvature, mechanical_work

time_steps = np.linspace(0, 100, 10)
results = [simulate_thermal_morphology(t) for t in time_steps]

print("Time(s) | Curvature(m^-1) | Mech_Work(J)")
print("-" * 40)
for t, (curv, work) in zip(time_steps, results):
    print(f"{t:7.1f} | {curv:15.6f} | {work:12.6f}")