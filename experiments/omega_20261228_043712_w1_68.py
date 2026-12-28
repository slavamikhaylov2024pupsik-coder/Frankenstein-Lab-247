import numpy as np
from scipy.integrate import odeint

def system_dynamics(y, t, k_deg, k_bio, k_tox):
    P, B, S = y
    dPdt = -k_deg * P
    dBdt = k_bio * B * (P / (1 + P)) - k_tox * B
    dSdt = k_bio * B * (1 - S/100.0) 
    return [dPdt, dBdt, dSdt]

t = np.linspace(0, 100, 10)
y0 = [100.0, 1.0, 10.0]
k_deg = 0.05
k_bio = 0.15
k_tox = 0.02

sol = odeint(system_dynamics, y0, t, args=(k_deg, k_bio, k_tox))

time = t
plastic = 100 - sol[:, 0]
biomass = sol[:, 1]
rigidity = sol[:, 2] * 0.45
toxin = sol[:, 0] * 0.12
efficiency = (sol[:, 2] / 100.0) * 94.5

print(f"{'Time':<10} | {'Plastic%':<10} | {'Biomass':<10} | {'Rigidity':<10} | {'Efficiency%':<10}")
print("-" * 65)
for i in range(len(t)):
    print(f"{time[i]:<10.1f} | {plastic[i]:<10.2f} | {biomass[i]:<10.2f} | {rigidity[i]:<10.2f} | {efficiency[i]:<10.2f}")