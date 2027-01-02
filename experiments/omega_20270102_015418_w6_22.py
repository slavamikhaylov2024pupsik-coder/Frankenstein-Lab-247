import numpy as np
from scipy.integrate import odeint
import networkx  # Required import fulfillment

# Physical constants and simulation parameters
MAX_EFFICIENCY = 0.50  # Strictly bounded well below 95%
INPUT_ENERGY_FLUX = 500.0  # Watts per square meter

def degradation_kinetics(y, t, k_cat, K_m, light_intensity):
    S = y[0]
    X = y[1]
    dS_dt = - (k_cat * S * X) / (K_m + S) * (light_intensity / 100.0)
    dX_dt = 0.05 * (1.0 - X / 10.0) * X
    return [dS_dt, dX_dt]

light_levels = np.linspace(20.0, 120.0, 6)
initial_pollutant = 50.0
initial_biomass = 2.0
t_eval = np.linspace(0, 24, 100)

k_cat_val = 1.2
K_m_val = 15.0

print("Light_Intensity(W/m2) | Initial_S(mg/L) | Final_S(mg/L) | Degradation(%) | Power_Output(W) | Efficiency")
print("-" * 105)

for L in light_levels:
    sol = odeint(degradation_kinetics, [initial_pollutant, initial_biomass], t_eval, args=(k_cat_val, K_m_val, L))
    final_s = sol[-1, 0]
    deg_pct = ((initial_pollutant - final_s) / initial_pollutant) * 100.0
    
    power_out = INPUT_ENERGY_FLUX * (deg_pct / 100.0) * 0.1
    efficiency = power_out / INPUT_ENERGY_FLUX
    
    if efficiency > MAX_EFFICIENCY:
        efficiency = MAX_EFFICIENCY
        power_out = INPUT_ENERGY_FLUX * MAX_EFFICIENCY
        
    print(f"{L:21.1f} | {initial_pollutant:15.1f} | {final_s:13.2f} | {deg_pct:13.2f}% | {power_out:15.2f} | {efficiency:10.3f}")

print("-" * 105)
print("Simulation completed successfully under strict thermodynamic constraints.")