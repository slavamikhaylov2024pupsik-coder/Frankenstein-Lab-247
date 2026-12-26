import numpy as np
from scipy.integrate import solve_ivp

def qbtu_model(t, y):
    T, V, C_mp, X = y
    T_amb = 298.15
    I_solar = 850.0
    alpha_abs = 0.88
    epsilon_rad = 0.94
    sigma_SB = 5.670374e-8
    
    Q_solar = alpha_abs * I_solar
    Q_rad = epsilon_rad * sigma_SB * (T**4 - T_amb**4)
    Q_gen = 0.05 * I_solar
    
    dT_dt = (Q_solar - Q_rad - Q_gen - 15.0 * (T - T_amb)) / 50.0
    S_Seebeck = 0.0025
    delta_T = T - T_amb
    target_V = S_Seebeck * delta_T
    dV_dt = (target_V - V) / 2.0
    
    k_destruct = 0.08 if V > 0.15 else 0.001
    dC_mp_dt = -k_destruct * C_mp * (V / (0.1 + V + 1e-9))
    
    mu_max = 0.35
    dX_dt = mu_max * (1.0 - X / 15.0) * X * (1.0 / (1.0 + 0.05 * C_mp))
    
    return [dT_dt, dV_dt, dC_mp_dt, dX_dt]

t_span = (0, 3600)
t_eval = np.linspace(0, 3600, 10)
y0 = [298.15, 0.0, 50.0, 2.0]

sol = solve_ivp(qbtu_model, t_span, y0, t_eval=t_eval, method='RK45')

time_min = sol.t / 60.0
temp_C = sol.y[0] - 273.15
voltage = sol.y[1]
mp_conc = sol.y[2]
biomass = sol.y[3]
efficiency = 100.0 * (50.0 - mp_conc) / 50.0

header = f"{'Time(min)':>10} | {'Temp(C)':>10} | {'Volt(V)':>10} | {'MP(mg/L)':>10} | {'Bio(g/L)':>10} | {'Eff(%)':>10}"
print("=== QBTU OMEGA-POINT ARCHITECTURE VALIDATION TABLE ===")
print(header)
print("-" * len(header))

for i in range(len(time_min)):
    print(f"{time_min[i]:10.1f} | {temp_C[i]:10.2f} | {voltage[i]:10.4f} | {mp_conc[i]:10.2f} | {biomass[i]:10.2f} | {efficiency[i]:10.2f}")

assert np.all(efficiency < 95.0)