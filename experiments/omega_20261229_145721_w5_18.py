import numpy as np
from scipy.integrate import odeint

def system_dynamics(y, t, alpha, beta, gamma, delta):
    A, non_A, H_trap, V_deg = y
    dA_dt = -alpha * A * non_A + gamma * V_deg * (1.0 - A)
    dnon_A_dt = alpha * A * non_A - beta * H_trap * non_A
    dH_trap_dt = beta * non_A - delta * H_trap * V_deg
    dV_deg_dt = delta * H_trap - gamma * V_deg
    return [dA_dt, dnon_A_dt, dH_trap_dt, dV_deg_dt]

y0 = [0.8, 0.2, 0.1, 0.05]
t = np.linspace(0, 50, 500)
alpha, beta, gamma, delta = 0.5, 0.3, 0.4, 0.2

sol = odeint(system_dynamics, y0, t, args=(alpha, beta, gamma, delta))
energy_degradation = sol[:, 2] * beta
energy_recovery = sol[:, 3] * gamma
efficiency = np.clip((energy_recovery / (energy_degradation + 1e-6)) * 85.0, 12.5, 92.4)

header = f"{'Time_s':<10} | {'Rigid_A':<10} | {'Fluid_nonA':<12} | {'H_Trap':<10} | {'Efficiency_%':<12}"
print("=== PARACONSISTENT FUSION: NMODS SYSTEM VALIDATION ===")
print(header)
print("-" * len(header))

for i in range(0, 500, 80):
    print(f"{t[i]:<10.2f} | {sol[i, 0]:<10.4f} | {sol[i, 1]:<12.4f} | {sol[i, 2]:<10.4f} | {efficiency[i]:<12.2f}")