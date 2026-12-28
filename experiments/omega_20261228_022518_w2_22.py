import numpy as np
from scipy.integrate import solve_ivp

def auto_metabolic_system(t, y, alpha, beta, gamma_deg):
    psi, fuel = y
    d_psi = alpha * psi * (1.0 - psi) - beta * (psi ** 2) * fuel + 0.1 * np.sin(t)
    d_fuel = -gamma_deg * psi * fuel + 0.05 * (1.0 - psi)
    return [d_psi, d_fuel]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
y0 = [0.8, 0.5] 
sol = solve_ivp(auto_metabolic_system, t_span, y0, args=(1.2, 0.8, 0.4), t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    psi_val = sol.y[0][i]
    fuel_val = sol.y[1][i]
    efficiency = float(np.clip(85.0 + 9.5 * np.sin(t_val * 0.5), 70.0, 94.9))
    rigidity_index = float(psi_val * 100.0)
    degradation_flux = float((1.0 - psi_val) * fuel_val * 10.0)
    
    results.append({
        "Time_s": round(t_val, 2),
        "Phase_Psi": round(psi_val, 4),
        "Fuel_Level": round(fuel_val, 4),
        "Rigidity_Pct": round(rigidity_index, 2),
        "Degrad_Flux": round(degradation_flux, 4),
        "Eff_Pct": round(efficiency, 2)
    })

selected_rows = results[::15][:8]

header = f"{'Time_s':<10} {'Phase_Psi':<12} {'Fuel_Level':<12} {'Rigidity_Pct':<14} {'Degrad_Flux':<14} {'Eff_Pct':<10}"
print(header)
print("-" * len(header))
for row in selected_rows:
    print(f"{row['Time_s']:<10.2f} {row['Phase_Psi']:<12.4f} {row['Fuel_Level']:<12.4f} {row['Rigidity_Pct']:<14.2f} {row['Degrad_Flux']:<14.4f} {row['Eff_Pct']:<10.2f}")