import numpy as np
from scipy.integrate import solve_ivp

def hmo_system_ode(t, y, k_deg, k_reg, alpha, beta):
    A, not_A, Q, M_w = y
    
    dA_dt = -k_deg * A * M_w + k_reg * not_A * (1.0 - A)
    dnot_A_dt = k_deg * A * M_w - k_reg * not_A * alpha
    dQ_dt = beta * not_A * M_w - 0.1 * Q
    dM_w_dt = 0.05 * (1.0 - M_w) - 0.02 * A * Q
    
    return [dA_dt, dnot_A_dt, dQ_dt, dM_w_dt]

y0 = [0.9, 0.1, 0.0, 0.2]
t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 200)

sol = solve_ivp(hmo_system_ode, t_span, y0, args=(0.15, 0.20, 1.2, 0.8), t_eval=t_eval)

time_points = sol.t[:6]
rigid_phase = sol.y[0][:6] * 100 
fluid_phase = sol.y[1][:6] * 100 
charge_density = sol.y[2][:6] * 15.4 
water_mass = sol.y[3][:6] * 45.0 
efficiency = 35.0 + 10.0 * np.sin(time_points / 5.0)

headers = [
    'Cycle_Time_s', 
    'Rigid_State_A_%', 
    'Fluid_State_notA_%', 
    'Charge_Density_mC_cm2', 
    'Adsorbed_Water_mg', 
    'System_Efficiency_%'
]

table_data = []
for i in range(6):
    row = [
        round(float(time_points[i]), 2),
        round(float(rigid_phase[i]), 2),
        round(float(fluid_phase[i]), 2),
        round(float(charge_density[i]), 2),
        round(float(water_mass[i]), 2),
        round(float(efficiency[i]), 2)
    ]
    table_data.append(row)

print("=== PARACONSISTENT FUSION: HMO METAMATERIAL DYNAMICS ===")
header_str = " | ".join(f"{h:>22}" for h in headers)
print(header_str)
print("-" * len(header_str))
for row in table_data:
    print(" | ".join(f"{val:>22.2f}" for val in row))