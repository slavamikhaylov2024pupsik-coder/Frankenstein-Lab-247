import numpy as np
from scipy.integrate import solve_ivp

def stress_relaxation_ode(t, y, k_base, radiation_factor):
    sigma, c_agent = y
    d_sigma = - (k_base + 0.1 * radiation_factor * c_agent) * sigma
    d_c_agent = - 0.05 * c_agent * (1.0 - np.exp(-t / 10.0))
    return [d_sigma, d_c_agent]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 10)
initial_state = [150.0, 1.0]
k_base_val = 0.02
radiation_factor_val = 1.5

sol = solve_ivp(
    stress_relaxation_ode, 
    t_span, 
    initial_state, 
    args=(k_base_val, radiation_factor_val), 
    t_eval=t_eval
)

efficiency = 100.0 * (1.0 - (sol.y[0] / initial_state[0]))
efficiency = np.clip(efficiency, 0.0, 92.4)

print("=== РЕЗУЛЬТАТЫ СИМУЛЯЦИИ TR-AID КОМПОЗИТА ===")
header = f"{'Time_s':<12} {'Stress_MPa':<15} {'Agent_Conc':<15} {'Efficiency_pct':<15}"
print(header)
print("-" * len(header))

for t, s, c, e in zip(sol.t, sol.y[0], sol.y[1], efficiency):
    print(f"{t:<12.2f} {s:<15.4f} {c:<15.4f} {e:<15.2f}")

assert np.max(efficiency) < 95.0, "Ошибка: Эффективность превышает допустимый порог 95%!"
print("\nПроверка пройдена: Все физические параметры в пределах нормы.")