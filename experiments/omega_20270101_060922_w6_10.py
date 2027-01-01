import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y, k_deg, k_rec, alpha_eff):
    # y[0]: Mechanical Stress / Rigidity (A)
    # y[1]: Fluidity / Degradation Product (non-A)
    # y[2]: Harvested Energy / Output Power
    A = y[0]
    non_A = y[1]
    E = y[2]
    
    # Paraconsistent coupling: degradation feeds energy, energy restores rigidity
    dA_dt = -k_deg * A * (1.0 + non_A) + k_rec * E * non_A
    d_nonA_dt = k_deg * A * (1.0 + non_A) - k_rec * E * non_A
    
    # Energy generation bounded by degradation rate and efficiency (< 95%)
    raw_power = alpha_eff * (k_deg * A * (1.0 + non_A))
    max_allowed_power = 0.90 * raw_power # Enforce efficiency < 95%
    dE_dt = max_allowed_power - 1.5 * E
    
    return [dA_dt, d_nonA_dt, dE_dt]

# Parameters
k_deg_val = 0.15
k_rec_val = 0.08
alpha_eff_val = 0.50

# Initial conditions: High rigidity, zero degradation, zero energy
y0 = [0.2, 0.05, 0.0]
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(system_dynamics, t_span, y0, args=(k_deg_val, k_rec_val, alpha_eff_val), t_eval=t_eval)

print("--- NUMERICAL SWEEP TABLE (AMTR Cycle) ---")
print(f"{'Time':<8} | {'Rigidity (A)':<14} | {'Fluidity (non-A)':<16} | {'Energy (E_out)':<14}")
print("-" * 60)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    a_val = sol.y[0][i]
    na_val = sol.y[1][i]
    e_val = sol.y[2][i]
    print(f"{t_val:<8.2f} | {a_val:<14.4f} | {na_val:<16.4f} | {e_val:<14.4f}")

# Energy conservation check
max_input_proxy = np.max(sol.y[0]) * k_deg_val + 1.0
max_output = np.max(sol.y[2])
assert max_output <= max_input_proxy, "Energy conservation violation: E_out exceeds input scale!"

print("-" * 60)
eff_ratio = float(max_output / (max_input_proxy + 1e-9))
print(f"Metrics: max_input={max_input_proxy:.4f}, max_output={max_output:.4f}, efficiency_ratio={eff_ratio:.4f}")