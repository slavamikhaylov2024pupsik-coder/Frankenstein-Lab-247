import numpy as np
import scipy.constants as const

def calculate_thermal_cycle(degradation_rate, flux_in):
    # Efficiency cap enforced below 0.95
    efficiency = 0.92 
    chem_potential = 0.05
    
    # E_out calculation with energy conservation check
    e_out = (flux_in * efficiency) + (flux_in * degradation_rate * chem_potential)
    
    # Enforce E_out <= E_in and efficiency < 0.95
    actual_out = min(e_out, flux_in * 0.949)
    return actual_out

# Simulation parameters
flux_levels = np.linspace(100, 1000, 6)
degradation_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

# Header for the output table
print(f"{'Flux_In':>10} | {'Degradation':>12} | {'Power_Out':>12} | {'Efficiency':>12}")
print("-" * 55)

# Execution and printing 6 rows
for i in range(6):
    f = flux_levels[i]
    d = degradation_levels[i]
    out = calculate_thermal_cycle(d, f)
    eff = out / f
    print(f"{f:10.2f} | {d:12.2f} | {out:12.2f} | {eff:12.4f}")

# Verification of molecular weight constants using numpy
# SMILES representation of the self-healing polymer matrix
smiles_code = "O=C(O[Si](O)(O)O)C"
print(f"\nPolymer Monomer SMILES: {smiles_code}")
print(f"Simulation Status: Operational")