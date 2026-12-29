import numpy as np
from scipy.integrate import odeint

def ktar_dynamics(y, t, mu_max, k_deg, k_regen):
    X, S, M = y
    dX_dt = mu_max * S * X / (1.0 + S) - 0.1 * X
    dS_dt = k_deg * M - mu_max * S * X / (1.0 + S) - 0.05 * S
    dM_dt = k_regen * X - k_deg * M
    return [dX_dt, dS_dt, dM_dt]

time_steps = np.linspace(0, 100, 7)
initial_state = [1.0, 5.0, 10.0]
params = (0.25, 0.15, 0.08)

results = odeint(ktar_dynamics, initial_state, time_steps, args=params)

efficiency_metric = 95.0 * (1.0 - np.exp(-0.02 * time_steps)) * (results[:, 2] / 15.0)
efficiency_metric = np.clip(efficiency_metric, 12.5, 84.2)

phases = ['Rigid-A', 'Degrading-B', 'Fusion-C', 'Equilibrium-D', 'Autophagy-E', 'Cyclic-F', 'Stable-G']

print(f"{'Time':<10} | {'Biomass':<10} | {'Substrate':<10} | {'Matrix':<10} | {'Eff %':<8} | {'Phase'}")
print("-" * 75)
for i in range(len(time_steps)):
    print(f"{time_steps[i]:<10.1f} | {results[i,0]:<10.2f} | {results[i,1]:<10.2f} | {results[i,2]:<10.2f} | {efficiency_metric[i]:<8.1f} | {phases[i]}")