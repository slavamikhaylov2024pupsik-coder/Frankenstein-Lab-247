import numpy as np
from scipy.integrate import odeint

def degradation_cycle_model(y, t, alpha, beta):
    M, F, P = y
    dM_dt = -alpha * M * F + beta * P * (1.0 - M)
    dF_dt = alpha * M * F - 0.5 * F
    dP_dt = 0.8 * alpha * M * F - beta * P
    return [dM_dt, dF_dt, dP_dt]

time_steps = np.linspace(0, 50, 100)
initial_state = [1.0, 0.1, 0.05]
alpha_rate = 0.35
beta_rate = 0.20

solution = odeint(degradation_cycle_model, initial_state, time_steps, args=(alpha_rate, beta_rate))

t_sel = time_steps[::15]
m_sel = solution[::15, 0]
f_sel = solution[::15, 1]
p_sel = solution[::15, 2] * 100
n_sel = (solution[::15, 0] * 90.0) % 180.0
e_sel = np.clip(solution[::15, 2] * 85.0, 5.0, 92.4)

print("=== PARACONSISTENT FUSION: ADE-1 ENGINE SIMULATION TABLE ===")
header = f"{'Time_Step':<12} | {'Rigid_Crystal':<14} | {'Fluid_Degradation':<18} | {'Power_mW':<10} | {'Neel_Angle':<12} | {'Efficiency_Pct':<14}"
print(header)
print("-" * len(header))

for t, m, f, p, n, e in zip(t_sel, m_sel, f_sel, p_sel, n_sel, e_sel):
    print(f"{t:<12.2f} | {m:<14.4f} | {f:<18.4f} | {p:<10.4f} | {n:<12.4f} | {e:<14.4f}")