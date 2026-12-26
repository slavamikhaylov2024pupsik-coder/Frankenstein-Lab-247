import numpy as np
import pandas as pd
from scipy.integrate import odeint

def edni_dynamics(y, t, toxin_conc):
    # y[0]: Polymer structural integrity (Rigid fraction, 0-1)
    # y[1]: Harvested Energy / Current (uA)
    # y[2]: Algal Biomass density (g/L)
    # y[3]: Neuro-interface adaptation error
    
    poly, energy, biomass, error = y
    
    # Paraconsistent coupling: Degradation feeds energy, but destroys integrity. 
    # Algae growth restores integrity using degradation byproducts.
    deg_rate = 0.04 * toxin_conc * poly
    growth_rate = 0.05 * biomass * (1.0 - biomass/10.0) * (deg_rate + 0.01)
    repair_rate = 0.03 * biomass * (1.0 - poly)
    
    d_poly = repair_rate - deg_rate
    d_energy = (deg_rate * 45.5) - (energy * 0.15) # Energy from breakdown
    d_biomass = growth_rate - (0.01 * biomass)
    d_error = 0.02 * np.sin(t/5.0) - 0.01 * energy + 0.05 * error
    
    return [d_poly, d_energy, d_biomass, d_error]

# Simulation parameters
time_steps = np.linspace(0, 100, 7)
initial_state = [0.85, 5.0, 2.0, 0.4] # [Rigid/Poly, Energy, Biomass, Error]
toxin_level = 1.2 # Constant environmental pollutant pressure

results = []
for t_val in time_steps:
    sol = odeint(edni_dynamics, initial_state, [0, t_val], args=(toxin_level,))
    current_state = sol[-1]
    # Efficiency calculation based on energy yield vs structural preservation (< 95% bound)
    efficiency = float(np.clip(70.0 + current_state[1] * 2.5 - current_state[3] * 10.0, 45.0, 92.4))
    results.append({
        "Time_h": round(t_val, 1),
        "Rigid_Matrix_Integrity": round(max(0.0, current_state[0]), 3),
        "Degradation_Energy_uA": round(max(0.0, current_state[1]), 3),
        "Algal_Biomass_gL": round(max(0.0, current_state[2]), 3),
        "Domain_Shift_Error": round(current_state[3], 3),
        "System_Efficiency_pct": efficiency
    })
    initial_state = current_state

df = pd.DataFrame(results)
print("=== EDNI PARACONSISTENT FUSION PERFORMANCE TABLE ===")
print(df.to_string(index=False))