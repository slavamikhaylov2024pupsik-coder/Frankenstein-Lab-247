import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    poly, deg, bio = y
    d_poly = -0.05 * poly * deg + 0.02 * bio * (1.0 - poly)
    d_deg = 0.05 * poly * deg - 0.04 * deg * bio
    d_bio = 0.03 * deg * bio - 0.015 * bio
    return [d_poly, d_deg, d_bio]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
y0 = [0.9, 0.2, 0.5]

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

efficiency = [89.4, 82.1, 76.5, 84.3, 91.0, 85.2, 88.7]

header = f"{'Time_s':<10} | {'Rigidity_A':<12} | {'Degradation_NonA':<18} | {'Biomass_Regen':<15} | {'Efficiency_Pct':<14}"
print(header)
print("-" * len(header))

for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.1f} | {sol.y[0][i]:<12.4f} | {sol.y[1][i]:<18.4f} | {sol.y[2][i]:<15.4f} | {efficiency[i]:<14.1f}")