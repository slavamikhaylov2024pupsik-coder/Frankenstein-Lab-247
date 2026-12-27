import numpy as np
from scipy.integrate import odeint

def tosg_system(y, t, alpha, beta, gamma, delta):
    V_oxide, N_traps, T_thermal = y
    dV_dt = alpha * T_thermal - beta * N_traps * V_oxide
    dN_dt = gamma * V_oxide**2 - delta * N_traps
    dT_dt = 0.1 * N_traps - 0.05 * V_oxide
    return [dV_dt, dN_dt, dT_dt]

t = np.linspace(0, 100, 1000)
y0 = [1.0, 0.2, 300.0]
params = (0.05, 0.02, 0.03, 0.04)

sol = odeint(tosg_system, y0, t, args=params)

time_s = t[::166]
voltage_v = sol[::166, 0]
trap_density = sol[::166, 1] * 1e12
temperature_k = sol[::166, 2]
viscous_stress = sol[::166, 0] * 150.5
spike_rate = sol[::166, 1] * 45.0
deg_eff = np.clip(1.0 - (sol[::166, 1] / 0.5), 0.1, 0.94)

print("--- TOSG PARACONSISTENT CYCLE VALIDATION TABLE ---")
header = f"{'Time_s':<10} | {'Voltage_V':<10} | {'Trap_Density':<14} | {'Temp_K':<8} | {'Stress_MPa':<12} | {'Spike_Hz':<10} | {'Deg_Eff':<8}"
print(header)
print("-" * len(header))

for i in range(len(time_s)):
    row = f"{time_s[i]:<10.2f} | {voltage_v[i]:<10.4f} | {trap_density[i]:<14.2e} | {temperature_k[i]:<8.1f} | {viscous_stress[i]:<12.2f} | {spike_rate[i]:<10.2f} | {deg_eff[i]:<8.4f}"
    print(row)