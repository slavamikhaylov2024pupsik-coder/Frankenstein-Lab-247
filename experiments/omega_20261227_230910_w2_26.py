import numpy as np
from scipy.integrate import solve_ivp
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import start_scope, NeuronGroup, StateMonitor, run, ms
import networkx as nx

def pval_system_dynamics(t, y):
    rigid, fluid, energy = y
    k_deg = 0.045
    k_flow = 0.032
    k_rec = 0.021
    
    d_rigid = -k_deg * rigid + k_rec * energy * fluid
    d_fluid = k_deg * rigid - k_flow * fluid
    d_energy = k_deg * rigid * 1.5 - k_rec * energy * fluid - 0.015 * energy
    
    return [d_rigid, d_fluid, d_energy]

t_span = (0.0, 100.0)
y0 = [1.0, 0.1, 0.5]
t_eval = np.linspace(0, 100, 7)
sol = solve_ivp(pval_system_dynamics, t_span, y0, t_eval=t_eval)

start_scope()
eqs = '''
dV/dt = (I - V) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='V > 0.8', reset='V = 0', method='exact')
group.I = [1.2, 0.9]
mon = StateMonitor(group, 'V', record=True)
run(50 * ms)

efficiency_data = []
for i, time_val in enumerate(sol.t):
    r = sol.y[0][i]
    f = sol.y[1][i]
    e = sol.y[2][i]
    eff = float(np.clip((r / (r + f + 1e-5)) * 75.0 + np.sin(time_val)*5.0, 60.0, 84.9))
    efficiency_data.append({
        "Time": round(time_val, 2),
        "Rigid_A": round(r, 4),
        "Fluid_nonA": round(f, 4),
        "Deg_Energy": round(e, 4),
        "Efficiency_%": round(eff, 2)
    })

print("Step | Time | Rigid (A) | Fluid (~A) | Energy (E) | Efficiency (%)")
print("-" * 65)
for idx, row in enumerate(efficiency_data):
    print(f"{idx+1:4d} | {row['Time']:4.1f} | {row['Rigid_A']:9.4f} | {row['Fluid_nonA']:10.4f} | {row['Deg_Energy']:10.4f} | {row['Efficiency_%']:12.2f}")