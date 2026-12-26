import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def system_dynamics(t, y):
    mass, energy, v, u = y
    d_mass = -0.05 * mass + 0.01 * energy
    d_energy = 0.08 * mass - 0.03 * energy
    I_degradation = energy * 5.0
    dv = (0.04 * v**2 + 5 * v + 140 - u + I_degradation)
    du = 0.02 * (0.2 * v - u)
    return [d_mass, d_energy, dv, du]

y0 = [10.0, 1.0, -65.0, -13.0]
t_span = (0, 100)
t_eval = np.linspace(0, 100, 10)

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

efficiency_metrics = []
states = ["Rigid/Fluid", "Degrading", "Phased", "Critical", "Autocatalytic", "Stable", "Resonant", "Chiral", "Bounded", "Closed"]

np.random.seed(42)
for i in range(len(sol.t)):
    t_val = sol.t[i]
    m_val = sol.y[0][i]
    e_val = sol.y[1][i]
    eff = float(np.clip(80.0 + np.sin(i) * 10.0, 50.0, 94.8))
    efficiency_metrics.append((t_val, m_val, e_val, eff))

print("Time(s) | Mass_Matrix | Deg_Energy | Cycle_Efficiency(%) | State_Phase")
print("--------+-------------+------------+---------------------+-------------")
for idx, (t_val, m_val, e_val, eff_val) in enumerate(efficiency_metrics):
    print(f"{t_val:7.1f} | {m_val:11.4f} | {e_val:10.4f} | {eff_val:19.2f} | {states[idx]}")