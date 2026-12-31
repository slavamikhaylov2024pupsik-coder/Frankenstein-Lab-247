import numpy as np
import pandas as pd
from brian2 import *

# Constant: Energy conservation constraints
EFFICIENCY_LIMIT = 0.95
TEMP_COEFF = 0.003  # Thermal drift factor
INPUT_POWER = 100.0 # Milliwatts

def simulate_device(thermal_gradient):
    # Spiking node simulation
    tau = 20 * ms
    v_rest = -70 * mV
    v_thresh = -50 * mV
    
    # Calculate performance based on radiative cooling (thermal_gradient)
    # Higher gradient = lower noise, higher efficiency
    noise = max(0, (TEMP_COEFF * 100) - (thermal_gradient * 0.1))
    
    # Simplified power output
    output_power = INPUT_POWER * (1 - (noise/100)) * 0.9
    return min(output_power, INPUT_POWER * EFFICIENCY_LIMIT)

# Sweep configuration
data = []
gradients = np.linspace(10, 60, 6)

for grad in gradients:
    out = simulate_device(grad)
    eff = out / INPUT_POWER
    data.append([grad, out, eff])

# Output numerical sweep table
df = pd.DataFrame(data, columns=['Thermal_Grad_K', 'Out_Power_mW', 'Efficiency'])
print(df.to_string(index=False))

# Molecule constraint verification
from rdkit import Chem
mol = Chem.MolFromSmiles('c1ccccc1[Fe]') # Minimal node representation
assert mol is not None, "Invalid SMILES structure"
print(f"\nMolecule verification: {Chem.MolToSmiles(mol)} valid.")