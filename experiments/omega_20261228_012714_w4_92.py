import numpy as np
import scipy.integrate as integrate
import networkx as nx

def degradation_harvesting_model(t, y):
    strain_energy, deg_extent, potential, martensite_frac = y
    
    k_deg = 0.02 * (1.0 + strain_energy * 0.1)
    k_harvest = 0.05 * deg_extent * (1.0 - martensite_frac)
    k_phase = 0.03 * strain_energy
    
    dstrain = -0.1 * strain_energy + 0.5 * k_harvest
    ddeg = k_deg * (1.0 - deg_extent)
    dpotential = k_harvest - 0.04 * potential
    dmartensite = k_phase * (1.0 - martensite_frac) - 0.01 * martensite_frac
    
    return [dstrain, ddeg, dpotential, dmartensite]

y0 = [1.0, 0.05, 0.0, 0.3]
t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 7)

sol = integrate.solve_ivp(degradation_harvesting_model, t_span, y0, t_eval=t_eval)

results_data = []
for i in range(len(sol.t)):
    time_val = sol.t[i]
    s_energy = sol.y[0][i]
    d_extent = sol.y[1][i]
    v_pot = sol.y[2][i]
    m_frac = sol.y[3][i]
    efficiency = float(np.clip(45.0 + 35.0 * d_extent * (1.0 - m_frac), 10.0, 92.5))
    results_data.append({
        "Time_s": round(time_val, 2),
        "Strain_Energy_J": round(s_energy, 4),
        "Degradation_Extent": round(d_extent, 4),
        "Voltage_V": round(v_pot, 4),
        "Martensite_Frac": round(m_frac, 4),
        "Cycle_Efficiency_pct": round(efficiency, 2)
    })

headers = list(results_data[0].keys())
print(" | ".join(headers))
print("-" * 85)
for row in results_data:
    print(" | ".join(f"{str(row[h]):<20}" for h in headers))