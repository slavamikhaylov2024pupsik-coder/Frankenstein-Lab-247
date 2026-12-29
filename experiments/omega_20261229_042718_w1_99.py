import numpy as np
from scipy.integrate import solve_ivp

def degradation_cycle_model(t, y):
    rigidity, fluidity, energy = y
    
    k_degrad = 0.04
    k_repair = 0.03
    alpha = 0.01
    
    dr_dt = k_degrad * energy - k_repair * fluidity
    df_dt = -dr_dt
    de_dt = -alpha * rigidity * energy + 0.05
    
    return [dr_dt, df_dt, de_dt]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 5)
y0 = [1.0, 0.2, 2.0]

sol = solve_ivp(degradation_cycle_model, t_span, y0, t_eval=t_eval)

print(f"{'Time':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Energy':<10}")
print("-" * 46)
for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.2f} | {sol.y[0][i]:<10.4f} | {sol.y[1][i]:<10.4f} | {sol.y[2][i]:<10.4f}")