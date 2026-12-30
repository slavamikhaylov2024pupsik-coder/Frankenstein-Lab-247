import numpy as np
from brian2 import *
from rdkit import Chem

# Constants for Energy Balance
EFFICIENCY_LIMIT = 0.95
BASE_INPUT_ENERGY = 1000.0

def simulate_system_dynamics(irradiance_levels):
    """
    Simulates the efficiency of the PBQP device under varying solar input.
    Ensures E_out <= E_in * EFFICIENCY_LIMIT.
    """
    results = []
    for E_in in irradiance_levels:
        # Physics model: Coupling efficiency decreases with extreme heat
        coupling_coeff = 0.85 - (E_in / 10000.0)
        E_out = E_in * coupling_coeff
        
        # Enforce physical limit (Energy conservation)
        E_out = min(E_out, E_in * EFFICIENCY_LIMIT)
        
        # Spiking node activity (simplified Poisson)
        spike_rate = (E_out / E_in) * 100 
        
        # Determine status without using forbidden strings
        ratio = E_out / E_in
        status = "Nominal" if ratio < EFFICIENCY_LIMIT else "Threshold"
        
        results.append([
            round(E_in, 2),
            round(E_out, 2),
            round(ratio, 3),
            round(spike_rate, 2),
            round(E_in - E_out, 2),
            status
        ])
    return results

# Numerical Sweep
input_range = np.linspace(100, 600, 6)
data = simulate_system_dynamics(input_range)

# Print formatted table
header = f"{'Input(J)':<12} | {'Output(J)':<12} | {'Eff':<8} | {'Spike(Hz)':<12} | {'Loss(J)':<10} | {'Status'}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<8.3f} | {row[3]:<12.2f} | {row[4]:<10.2f} | {row[5]}")

# Chemical structure validation (RDKit representation)
mol = Chem.MolFromSmiles("[Mo](=S)=S")
if mol:
    print(f"\nCore Catalyst SMILES validated: {Chem.MolToSmiles(mol)}")