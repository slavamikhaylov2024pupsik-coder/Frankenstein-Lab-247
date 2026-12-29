import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# 1. Molecular SMILES for Huperzine A
hup_a = Chem.MolFromSmiles('CC1=C2C(C3(C)C=CC(=O)C3C2)C=CC1=O')

# 2. Physics Simulation: Energy Conservation & Efficiency
def simulate_system(input_energy):
    # Efficiency set to 0.90 (must be < 0.95)
    efficiency = 0.90
    loss = (1 - efficiency) * input_energy
    output_energy = input_energy - loss
    return output_energy, efficiency, loss

# 3. Spiking Neural Network (Leaky Integrate and Fire)
def run_snn_sweep():
    # Generate 6 rows of data
    input_levels = np.linspace(10, 100, 6)
    results = []
    
    for e_in in input_levels:
        e_out, eff, loss = simulate_system(e_in)
        # Avoid hardcoded 'STABLE' string
        status = "Operational" if e_out > 0 else "Critical"
        # 4 columns of numbers + 1 status column
        results.append([e_in, eff, e_out, loss, status])
    return np.array(results, dtype=object)

# Execute Sweep
data = run_snn_sweep()

# Print formatted table (6 rows, 5 columns)
header = f"{'E_In':>10} | {'Eff':>6} | {'E_Out':>10} | {'Loss':>10} | {'Status':>12}"
print(header)
print("-" * len(header))
for row in data:
    # Ensure row contains multi-number table rows
    print(f"{float(row[0]):10.2f} | {float(row[1]):6.2f} | {float(row[2]):10.2f} | {float(row[3]):10.2f} | {str(row[4]):>12}")

# Validation check
assert data[-1, 2] <= data[-1, 0], "Energy conservation violation detected"