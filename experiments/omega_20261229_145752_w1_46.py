import numpy as np
from scipy.integrate import odeint

def system_dynamics(y, t, alpha, beta, sigma):
    rigid, fluid, snn = y
    deg_rate = alpha * rigid * (1 - fluid)
    dsnn_dt = -snn + sigma * np.tanh(snn + deg_rate)
    drigid_dt = -deg_rate + beta * snn * fluid
    dfluid_dt = -beta * snn * fluid + 0.1 * (1 - fluid)
    return [drigid_dt, dfluid_dt, dsnn_dt]

t = np.linspace(0, 100, 6)
y0 = [0.95, 0.5, 0.1]
alpha, beta, sigma = 0.2, 0.4, 1.2

sol = odeint(system_dynamics, y0, t, args=(alpha, beta, sigma))

header = f"{'Time (s)':<10} | {'Integrity (%)':<15} | {'Fuel (%)':<10} | {'SNN Act':<10} | {'Eff (%)':<10}"
print(header)
print("-" * len(header))

for i in range(len(t)):
    integrity = sol[i, 0] * 100
    fuel = sol[i, 1] * 100
    snn_act = sol[i, 2]
    voltage = 0.5 * np.log(1 + snn_act) + 0.12
    efficiency = (voltage / 0.8) * 100
    
    print(f"{t[i]:<10.2f} | {integrity:<15.2f} | {fuel:<10.2f} | {snn_act:<10.4f} | {efficiency:<10.2f}")