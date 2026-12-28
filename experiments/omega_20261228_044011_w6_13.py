import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    r, v, e = y # r: rigidity (0 to 1), v: voltage (V), d: degradation rate
    # Paraconsistent dynamic equations coupling structural degradation to energy harvesting
    dr_dt = -0.15 * r * (1.0 - r) + 0.08 * (1.0 - r) # Self-healing vs degradation
    dv_dt = 0.5 * (1.0 - r) - 0.05 * v               # Voltage driven by material degradation
    de_dt = 0.2 * r * v                              # Energy accumulation cycle
    return [dr_dt, dv_dt, de_dt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)
y0 = [0.9, 0.0, 0.0]
sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

print("Time(s) | Rigidity(A) | Voltage(V) | Energy(J) | State")
print("-" * 55)
states = ["Rigid", "Degrading", "Fusing", "Harvesting", "Healing", "Stable", "Cyclic"]
for i in range(len(sol.t)):
    print(f"{sol.t[i]:7.1f} | {sol.y[0][i]:11.4f} | {sol.y[1][i]:10.4f} | {sol.y[2][i]:9.4f} | {states[i]}")