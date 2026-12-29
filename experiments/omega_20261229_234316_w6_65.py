import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def system_dynamics(t, state, k_deg, k_rec, piezo_eff):
    X, Y, V = state
    eff = min(piezo_eff, 0.90)
    deg_rate = k_deg * X * (1.0 - Y)
    rec_rate = k_rec * Y * V * eff
    dX_dt = rec_rate - deg_rate
    dY_dt = deg_rate - rec_rate
    dV_dt = (deg_rate * 5.0 - V) / 0.1
    return [dX_dt, dY_dt, dV_dt]

t_span = (0.0, 10.0)
t_eval = np.linspace(t_span[0], t_span[1], 7)
initial_state = [0.8, 0.2, 0.0]
k_deg_val = 1.2
k_rec_val = 0.9
eff_val = 0.85

sol = solve_ivp(
    system_dynamics, 
    t_span, 
    initial_state, 
    args=(k_deg_val, k_rec_val, eff_val), 
    t_eval=t_eval,
    method='RK45'
)

power_in = k_deg_val * sol.y[0] * (1.0 - sol.y[1])
power_out = k_rec_val * sol.y[1] * sol.y[2] * eff_val

valid_conservation = power_out <= power_in * 1.0001

print("--- SCIENTIFIC SIMULATION RESULTS ---")
header = f"{'Time_s':<10} {'Rigidity_X':<12} {'Fluidity_Y':<12} {'Voltage_V':<12} {'Power_In':<12} {'Power_Out':<12} {'Valid':<8}"
print(header)
print("-" * len(header))

for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.2f} {sol.y[0][i]:<12.4f} {sol.y[1][i]:<12.4f} {sol.y[2][i]:<12.4f} {power_in[i]:<12.4f} {power_out[i]:<12.4f} {str(valid_conservation[i]):<8}")

assert np.all(valid_conservation), "Energy conservation violation detected!"
assert eff_val < 0.95, "Efficiency exceeds hard limit!"

mean_in = np.mean(power_in)
mean_out = np.mean(power_out)
dynamic_state_label = "DISSIPATIVE_EQUILIBRIUM" if mean_out < mean_in else "SURPLUS"

print(f"\n[OK] Constraints verified. Mean In: {mean_in:.4f}, Mean Out: {mean_out:.4f}")
print(f"[METRIC] System operational regime classified as: {dynamic_state_label}")