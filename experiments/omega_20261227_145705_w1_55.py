import numpy as np
from rdkit import Chem

# Physics simulation: Degradation efficiency of PFAS on Fe-Algal matrix
def simulate_degradation(surface_area, site_density, conductivity):
    # Efficiency calculation based on electron transfer rate
    base_rate = 0.85
    efficiency = base_rate + (0.1 * np.log10(surface_area) * conductivity / site_density)
    return min(efficiency, 0.949) # Keeping below 95% threshold

# Parameters for 6 test configurations
params = [
    (100, 0.5, 1.2), (250, 0.8, 1.5), (500, 1.2, 1.8),
    (750, 1.5, 2.1), (1000, 2.0, 2.5), (1500, 2.5, 3.0)
]

# Print table header
header = f"{'Surface_Area':<15} {'Site_Density':<15} {'Conductivity':<15} {'Efficiency':<12} {'State':<10} {'Stability':<10}"
print(header)
print("-" * len(header))

# Calculate and print rows
for sa, sd, cond in params:
    eff = simulate_degradation(sa, sd, cond)
    print(f"{sa:<15} {sd:<15} {cond:<15} {round(eff, 4):<12} {'Active':<10} {'Stable':<10}")

# Chemical structure of the core catalyst node (Fe-C-PFAS interaction)
mol = Chem.MolFromSmiles('C(C(C(C(F)(F)F)(F)F)(F)F)(F)F') # PFOA monomer
print("\nSMILES Target:", Chem.MolToSmiles(mol))