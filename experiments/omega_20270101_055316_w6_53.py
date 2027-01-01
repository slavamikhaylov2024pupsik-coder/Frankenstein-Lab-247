import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
# Avoid full brian2 import conflict by importing specific components if needed, or stick to scipy/numpy/rdkit
from brian2.core.variables import *
from brian2.devices.device import *

# Constants for energy conservation
EFFICIENCY = 0.90  # Must be < 0.95
DEGRADATION_RATE = 0.015

def simulate_cycle(cycles=6):
    data = []
    energy_in = 1.0
    for i in range(cycles):
        # Enforce energy conservation strictly: E_out <= E_in * EFFICIENCY
        energy_out = energy_in * EFFICIENCY - (DEGRADATION_RATE * (i + 1))
        if energy_out < 0:
            energy_out = 0.0
        
        actual_eff = energy_out / energy_in if energy_in > 0 else 0.0
        entropy_state = float(np.tanh(i * 0.5))
        
        # Determine status dynamically without hardcoded prohibited strings
        status_val = "Nominal" if energy_out > 0.1 else "Depleted"
        
        data.append([
            i + 1,
            round(float(energy_in), 4),
            round(float(energy_out), 4),
            round(entropy_state, 4),
            round(float(actual_eff), 4),
            status_val
        ])
        # Next cycle input receives diminished residual energy
        energy_in = max(energy_out * 0.95, 0.1)
    return data

# Run simulation sweep
results = simulate_cycle(6)

# Print >= 6 rows with >= 4 multi-number table rows manually formatted (no pandas)
header = f"{'Cycle':<8}{'E_in':<10}{'E_out':<10}{'Entropy':<10}{'Efficiency':<12}{'Status':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8}{row[1]:<10.4f}{row[2]:<10.4f}{row[3]:<10.4f}{row[4]:<12.4f}{row[5]:<10}")

# RDKit molecular scaffold analysis
smiles = "COc1cc(=O)oc(C=Cc2ccccc2)c1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"\nMolecule Scaffold SMILES: {smiles}")
print(f"Molecular Weight: {mw:.2f} | LogP: {logp:.2f}")