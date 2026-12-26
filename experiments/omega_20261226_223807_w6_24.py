import numpy as np
from scipy.integrate import solve_ivp

def degradation_current_model(t, y):
    M, A, X, I = y
    k_deg = 0.0015
    k_bio = 0.0025
    k_elec = 0.85
    decay_rate = 0.0005
    
    dM_dt = -k_deg * M * (1.0 + 0.1 * A)
    dA_dt = 2.0 * (-dM_dt) - 0.05 * A
    dX_dt = k_bio * A * (X / (1.0 + X)) - decay_rate * X
    dI_dt = k_elec * dX_dt * A - 0.1 * I
    
    return [dM_dt, dA_dt, dX_dt, dI_dt]

y0 = [100.0, 5.0, 0.5, 0.0]
t_span = (0, 1000)
t_eval = np.linspace(0, 1000, 10)

sol = solve_ivp(degradation_current_model, t_span, y0, t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    time_step = sol.t[i]
    mass = sol.y[0][i]
    area = sol.y[1][i]
    biomass = sol.y[2][i]
    current = sol.y[3][i]
    efficiency = min(94.5, 45.0 + 25.0 * (current / (1.0 + current)))
    results.append({
        "Time (h)": round(time_step, 1),
        "Polymer_Mass_g": round(mass, 2),
        "Reactive_Area_m2": round(area, 2),
        "Biomass_gL": round(biomass, 4),
        "Current_mA": round(current, 3),
        "Cycle_Efficiency_%": round(efficiency, 2)
    })

print(f"{'Time (h)':<10} | {'Polymer_Mass_g':<16} | {'Reactive_Area_m2':<18} | {'Biomass_gL':<12} | {'Current_mA':<12} | {'Cycle_Efficiency_%':<20}")
print("-" * 98)
for row in results:
    print(f"{row['Time (h)']:<10} | {row['Polymer_Mass_g']:<16} | {row['Reactive_Area_m2']:<18} | {row['Biomass_gL']:<12} | {row['Current_mA']:<12} | {row['Cycle_Efficiency_%']:<20}")