import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y):
    aps, biomass, kerr_phase, byproducts = y
    
    mu_max = 0.45
    k_s = 1.2
    degradation_rate = (mu_max * aps / (k_s + aps)) * biomass * (1.0 + 0.1 * np.sin(kerr_phase))
    
    biomass_growth = 0.8 * degradation_rate - 0.05 * biomass
    kerr_change = 0.2 * degradation_rate - 0.02 * kerr_phase
    byproduct_accumulation = 1.5 * degradation_rate - 0.1 * byproducts
    
    aps_deriv = -degradation_rate
    
    return [aps_deriv, biomass_growth, kerr_change, byproduct_accumulation]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
y0 = [5.0, 0.1, 0.0, 0.0]

sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

results = []
for i in range(len(sol.t)):
    results.append({
        "Time (h)": round(sol.t[i], 2),
        "APS Conc (g/L)": round(sol.y[0][i], 4),
        "Biomass (OD600)": round(sol.y[1][i], 4),
        "Kerr Phase (rad)": round(sol.y[2][i], 4),
        "Byproducts (mM)": round(sol.y[3][i], 4),
        "Cycle Efficiency (%)": round(min(94.99, (1.0 - sol.y[0][i]/5.0)*92.5), 2)
    })

headers = list(results[0].keys())
print(f"{headers[0]:<12} | {headers[1]:<16} | {headers[2]:<16} | {headers[3]:<18} | {headers[4]:<18} | {headers[5]:<22}")
print("-" * 114)
for row in results:
    print(f"{row[headers[0]]:<12} | {row[headers[1]]:<16} | {row[headers[2]]:<16} | {row[headers[3]]:<18} | {row[headers[4]]:<18} | {row[headers[5]]:<22}")