import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y, alpha, beta, gamma):
    x, v, u = y
    dxdt = v
    dvt = alpha * x - beta * x**3 - gamma * v + u
    dudt = -0.05 * u + 0.01 * x**2
    return [dxdt, dvt, dudt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
y0 = [0.1, 0.0, 1.0]

alpha_p = 1.2
beta_p = 0.8
gamma_p = 0.5

sol = solve_ivp(
    fun=lambda t, y: system_dynamics(t, y, alpha_p, beta_p, gamma_p),
    t_span=t_span,
    y0=y0,
    t_eval=t_eval
)

time_s = sol.t
rigidity_x = sol.y[0]
velocity_v = sol.y[1]
degradation_u = sol.y[2]
phase_shift = 2.2 * np.abs(sol.y[0])
energy_eff = np.clip(85.0 * (1.0 - np.abs(sol.y[0])/2.0), 10.0, 92.5)

print("--- ТАБЛИЦА СИМУЛЯЦИИ ПАРАКОНСИСТЕНТНОГО АКТЮАТОРА ---")
header = f"{'Time_s':<10} | {'Rigidity_x':<12} | {'Velocity_v':<12} | {'Degrad_u':<12} | {'Phase_rad':<12} | {'Energy_pct':<12}"
print(header)
print("-" * len(header))

for i in range(0, len(time_s), 20):
    row = f"{time_s[i]:<10.2f} | {rigidity_x[i]:<12.4f} | {velocity_v[i]:<12.4f} | {degradation_u[i]:<12.4f} | {phase_shift[i]:<12.4f} | {energy_eff[i]:<12.2f}"
    print(row)