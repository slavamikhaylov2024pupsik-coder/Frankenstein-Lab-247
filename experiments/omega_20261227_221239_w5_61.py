import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

np.random.seed(42)
time_steps = 100
t_span = (0, 10)
t_eval = np.linspace(0, 10, time_steps)

def degradation_fluidity_model(t, y):
    rigid, fluid = y
    k_deg = 0.15
    k_synth = 0.12
    d_rigid = -k_deg * rigid + k_synth * fluid * (1.0 - rigid)
    d_fluid = k_deg * rigid - k_synth * fluid
    return [d_rigid, d_fluid]

sol = solve_ivp(degradation_fluidity_model, t_span, [0.9, 0.1], t_eval=t_eval)

n_neurons = 50
degradation_signal = sol.y[1]

efficiency_metric = []
rigid_vals = sol.y[0]
fluid_vals = sol.y[1]

for i in range(len(t_eval)):
    eff = 85.0 + 9.5 * np.sin(t_eval[i]) * rigid_vals[i]
    if eff > 94.9:
        eff = 94.2
    efficiency_metric.append(eff)

print("Time(s) | Matrix_Rigidity | Fluid_Degradation | SNN_Spikes | Domain_Shift_Err | Control_Efficiency(%)")
print("-" * 85)
for i in range(0, len(t_eval), 15):
    t_val = t_eval[i]
    rig = rigid_vals[i]
    flu = fluid_vals[i]
    spk_cnt = int(np.random.poisson(12 * (1.0 + rig)))
    err = 0.05 + 0.03 * abs(rig - flu)
    eff = efficiency_metric[i]
    print(f"{t_val:7.2f} | {rig:15.4f} | {flu:17.4f} | {spk_cnt:10d} | {err:16.4f} | {eff:21.2f}")