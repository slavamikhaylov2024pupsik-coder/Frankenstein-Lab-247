import numpy as np
from scipy.integrate import solve_ivp

# Параконсистентная модель динамики: Жесткость (Rigid) vs Текучесть/Распад (Fluid/Degradation)
# Переменные: 
# x[0] - концентрация поллютантов / микропластика (C, мг/л)
# x[1] - степень жесткости полимерного каркаса (S, от 0 до 1)
# x[2] - генерируемый электрохимический ток (I, мкА)
# x[3] - степень ферментативной активности / текучести зоны деградации (F, от 0 до 1)

def paraconsistent_system(t, x, k_deg, k_rigid, k_current):
    C, S, I, F = x
    
    # Противоречие: деградация поллютанта (dC/dt < 0) подстегивает текучесть (dF/dt > 0), 
    # но текучесть восстанавливает жесткость каркаса (dS/dt > 0) через образование новых сшивок.
    dC_dt = -k_deg * C * F / (1.0 + S)
    dS_dt = k_rigid * (1.0 - S) * F - 0.05 * S * C
    dI_dt = k_current * (-dC_dt) * S - 0.1 * I
    dF_dt = 0.2 * C * (1.0 - F) - 0.15 * S * F
    
    return [dC_dt, dS_dt, dI_dt, dF_dt]

# Параметры симуляции
t_span = (0, 100)
t_eval = np.linspace(0, 100, 7) # Для генерации таблицы из >= 6 строк
initial_state = [50.0, 0.2, 0.0, 0.1] # C, S, I, F
params = (0.08, 0.12, 0.5)

sol = solve_ivp(paraconsistent_system, t_span, initial_state, args=params, t_eval=t_eval)

# Вывод результатов в табличном виде
print("Time(h) | Pollutant(mg/L) | Rigidity(S) | Current(uA) | Fluidity(F) | Efficiency(%)")
print("-" * 75)

efficiency_list = []
for i in range(len(sol.t)):
    c = sol.y[0][i]
    s = sol.y[1][i]
    curr = sol.y[2][i]
    f = sol.y[3][i]
    # Расчет эффективности деструкции относительно начальной концентрации (50 мг/л)
    eff = (1.0 - (c / 50.0)) * 100.0
    efficiency_list.append(eff)
    print(f"{sol.t[i]:7.1f} | {c:15.2f} | {s:11.3f} | {curr:11.3f} | {f:11.3f} | {eff:12.2f}")

print("-" * 75)
print(f"Final System State Validation: Max Efficiency = {max(efficiency_list):.2f}% (Target < 95%)")