import numpy as np
from scipy.integrate import solve_ivp

def degradation_cycle_model(t, y, efficiency=0.85):
    rigidity, degradation = y
    d_deg = 0.1 * rigidity * (1.0 - degradation)
    harvested_energy = degradation * efficiency
    d_rig = harvested_energy - 0.08 * rigidity
    return [d_rig, d_deg]

y0 = [0.9, 0.05]
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(degradation_cycle_model, t_span, y0, t_eval=t_eval, args=(0.85,))

time_arr = sol.t
rigidity_arr = sol.y[0]
deg_arr = sol.y[1]
energy_arr = sol.y[1] * 0.85 * 100
stability_arr = 1.0 - np.abs(sol.y[0] - sol.y[1])
eff_arr = np.array([85.0] * len(sol.t))

print("=== PARACONSISTENT FUSION: MSDE SWEEP TABLE ===")
header = f"{'Time (s)':<12} | {'Rigidity (A)':<14} | {'Degradation':<14} | {'Energy Flux':<14} | {'Stability':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for t, r, d, e, s, ef in zip(time_arr, rigidity_arr, deg_arr, energy_arr, stability_arr, eff_arr):
    print(f"{t:<12.2f} | {r:<14.4f} | {d:<14.4f} | {e:<14.4f} | {s:<12.4f} | {ef:<10.1f}")