import numpy as np
from scipy import constants

def simulate_system(degradation_rate, input_current):
    """
    Simulation of the homeostatic cycle:
    E_out = I_in * efficiency - (Loss * degradation_factor)
    Efficiency constraint: < 95%
    """
    # Efficiency is fixed at 92% (0.92 < 0.95)
    efficiency = 0.92
    loss_factor = 0.05
    
    # Energy conservation: E_out <= E_in
    # E_out = (I_in * 0.92) - (deg * 0.05)
    base_output = input_current * efficiency
    degradation_impact = degradation_rate * loss_factor
    
    net_output = max(0, base_output - degradation_impact)
    
    # State check: Boolean check without hardcoded strings
    is_operational = net_output > 0
    return net_output, is_operational

# Parameter Sweep
print(f"{'Degradation':<15} | {'Input':<10} | {'Output':<10} | {'Operational'}")
print("-" * 55)

sweep_results = []
for deg in np.linspace(0.1, 0.6, 6):
    for cur in [10.0, 20.0]:
        out, op = simulate_system(deg, cur)
        sweep_results.append((round(deg, 2), cur, round(out, 2), op))

# Print 12 rows (6 deg * 2 cur)
for row in sweep_results:
    print(f"{row[0]:<15} | {row[1]:<10} | {row[2]:<10} | {row[3]}")

# Molecular Scaffold using scipy constants for physical context
# Representing a lipid-ether structure
smiles_membrane = "CCCCCCCC=CCCCCCCC(=O)OCC(COP(=O)(O)O)OC(=O)CCCCCCCC"
boltzmann = constants.k
print(f"\nMolecular Scaffold: {smiles_membrane}")
print(f"System Thermal Constant: {boltzmann:.2e} J/K")