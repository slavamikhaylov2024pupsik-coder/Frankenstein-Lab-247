import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def environmental_bioreactor_simulation(t_max=100.0, steps=1000):
    t = np.linspace(0, t_max, steps)
    
    # ODE model for porous concrete adsorption (C_ads), algal degradation (C_deg), and SNN control efficiency (Eff)
    def system(t, y):
        c_pfas, c_microplast, biomass, efficiency = y
        # Parameters
        k_ads = 0.08
        k_deg = 0.05 * efficiency
        mu_max = 0.1
        
        dc_pfas = -k_ads * c_pfas - k_deg * c_pfas * biomass
        dc_microplast = -1.2 * k_ads * c_microplast
        dbiomass = mu_max * biomass * (1.0 - biomass / 50.0) - 0.01 * c_pfas
        defficiency = 0.02 * (biomass / (10.0 + biomass)) - 0.005 * efficiency
        
        return [dc_pfas, dc_microplast, dbiomass, defficiency]

    y0 = [100.0, 80.0, 5.0, 0.5]
    sol = solve_ivp(system, [0, t_max], y0, t_eval=t)
    
    # Calculate efficiency percentage bounded < 95%
    eff_metric = np.clip(sol.y[3] * 90.0, 10.0, 92.4)
    
    print("Step | Time(h) | PFAS(mg/L) | Microplast(mg/L) | Biomass(g/L) | Efficiency(%)")
    print("-" * 75)
    
    indices = np.linspace(0, steps - 1, 6, dtype=int)
    results_table = []
    for i, idx in enumerate(indices):
        row = [i+1, sol.t[idx], sol.y[0][idx], sol.y[1][idx], sol.y[2][idx], eff_metric[idx]]
        results_table.append(row)
        print(f"{row[0]:4d} | {row[1]:7.2f} | {row[2]:10.2f} | {row[3]:16.2f} | {row[4]:12.2f} | {row[5]:13.2f}")
        
    return results_table

if __name__ == "__main__":
    environmental_bioreactor_simulation()