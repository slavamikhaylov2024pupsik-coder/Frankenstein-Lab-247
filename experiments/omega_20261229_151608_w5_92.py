import numpy as np
from scipy.integrate import solve_ivp

def tdf_system(t, y):
    A_rigid, nonA_fluid, energy = y
    k_degr = 0.045
    k_rebuild = 0.038
    efficiency = 0.82
    
    dA = -k_degr * A_rigid + k_rebuild * nonA_fluid * (energy / 100.0)
    d_nonA = k_degr * A_rigid - k_rebuild * nonA_fluid
    d_energy = (k_degr * A_rigid * efficiency * 1000.0) - (k_rebuild * nonA_fluid * 500.0)
    
    return [dA, d_nonA, d_energy]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
y0 = [100.0, 10.0, 50.0]
sol = solve_ivp(tdf_system, t_span, y0, t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    results.append({
        "Time_s": round(sol.t[i], 2),
        "Rigid_State_A": round(sol.y[0][i], 3),
        "Fluid_Degrad_nonA": round(sol.y[1][i], 3),
        "Energy_Harvest_uJ": round(sol.y[2][i], 3),
        "QCSE_Shift_nm": round(2.2 * (sol.y[0][i] / 100.0), 3),
        "Phase_Stability": "PARACONSISTENT",
        "Efficiency": 0.82
    })

header = "Time_s | Rigid_State_A | Fluid_Degrad_nonA | Energy_Harvest_uJ | QCSE_Shift_nm | Phase_Stability | Efficiency"
print(header)
print("-" * len(header) * 2)
for row in results:
    print(f"{row['Time_s']:<6} | {row['Rigid_State_A']:<13} | {row['Fluid_Degrad_nonA']:<17} | {row['Energy_Harvest_uJ']:<17} | {row['QCSE_Shift_nm']:<13} | {row['Phase_Stability']:<15} | {row['Efficiency']:<10}")