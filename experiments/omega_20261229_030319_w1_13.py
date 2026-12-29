import numpy as np
from scipy.constants import c, epsilon_0
import networkx as nx

def calculate_spiking_efficiency(radius_of_curvature, strain_tensor_val, pollutant_density):
    """
    Models the efficiency of PFAS degradation based on THz localization 
    and domain wall strain interaction.
    """
    dispersion_k = 1.0 / (radius_of_curvature * 1e-6) 
    m_dw = strain_tensor_val * 0.85 
    base_eff = 0.65
    efficiency = base_eff + (0.30 * np.tanh(dispersion_k * m_dw / pollutant_density))
    return min(efficiency, 0.949)

radii = [100, 150, 200, 250, 300, 500] 
strains = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06] 
pollutant_loads = [0.5, 0.5, 0.8, 1.2, 1.5, 2.0] 

results = []
for r, s, p in zip(radii, strains, pollutant_loads):
    eff = calculate_spiking_efficiency(r, s, p)
    results.append({
        "radius": r,
        "strain": s,
        "pollutant": p,
        "efficiency": eff
    })

print(f"{'Radius (um)':<12} | {'Strain':<8} | {'Pollutant':<10} | {'Efficiency':<10}")
print("-" * 48)
for res in results:
    print(f"{res['radius']:<12} | {res['strain']:<8} | {res['pollutant']:<10} | {res['efficiency']:<10.4f}")