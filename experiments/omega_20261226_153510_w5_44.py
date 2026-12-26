import numpy as np
from scipy.integrate import solve_ivp

def mma_system(t, y):
    S, E, R, N = y
    k_deg = 0.04
    alpha = 0.8
    beta = 0.5
    gamma = 0.6
    
    dS_dt = -k_deg * S * (1.0 + N)
    dE_dt = alpha * k_deg * S - 0.1 * E
    dR_dt = beta * E * (1.0 - R) - gamma * (1.0 - R) * N
    dN_dt = 0.5 * E - 0.2 * N
    
    return [dS_dt, dE_dt, dR_dt, dN_dt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 10)
y0 = [2.0, 0.1, 0.5, 0.0]

sol = solve_ivp(mma_system, t_span, y0, t_eval=t_eval)

header = f"{'Time_s':<10} | {'Substrate_S':<12} | {'Energy_E':<10} | {'Rigidity_A':<12} | {'Eff_Pct':<8}"
print("=== METABOLI-MORPHIC ACTUATOR (MMA) SIMULATION RESULTS ===")
print(header)
print("-" * len(header))

for i, time_val in enumerate(sol.t):
    s_val = sol.y[0][i]
    e_val = sol.y[1][i]
    r_val = sol.y[2][i]
    efficiency_pct = min(92.5, 45.0 + 25.0 * (1.0 - s_val / 2.0))
    
    print(f"{round(time_val, 2):<10} | {round(s_val, 4):<12} | {round(e_val, 4):<10} | {round(r_val, 4):<12} | {round(efficiency_pct, 2):<8}")