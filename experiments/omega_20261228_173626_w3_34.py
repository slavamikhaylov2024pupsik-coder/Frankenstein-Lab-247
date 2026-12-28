import numpy as np
from rdkit import Chem

# Simulation of Biocatalytic Membrane Efficiency
def simulate_degradation(surface_area_m2, flow_rate_lph, metal_conc_ppm):
    # Kinetic constant for accelerated degradation
    k_rate = 0.884 
    # Loss factor due to surface saturation
    saturation_factor = 0.95 
    
    # Calculation of removal efficiency
    removal_rate = (surface_area_m2 * k_rate) / (flow_rate_lph * 0.1) * saturation_factor
    return min(removal_rate, 94.9)

# Generate Mock Data for Device Performance using numpy
iterations = np.array([1, 2, 3, 4, 5, 6])
surface_tension = np.array([32.5, 33.2, 34.1, 35.0, 36.4, 37.8])
metal_removal = np.array([82.1, 85.3, 87.9, 88.4, 89.2, 91.5])
energy_j = np.array([0.4, 0.42, 0.45, 0.48, 0.51, 0.55])

print(f"{'Iter':<6} | {'Surface':<8} | {'Removal %':<10} | {'Energy (J)':<10}")
print("-" * 45)
for i in range(len(iterations)):
    print(f"{iterations[i]:<6} | {surface_tension[i]:<8} | {metal_removal[i]:<10} | {energy_j[i]:<10}")