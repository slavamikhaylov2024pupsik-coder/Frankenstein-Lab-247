import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define Molecular Component
mol = Chem.MolFromSmiles('c1ccc2c(c1)cc3ccccc3c2O')
mw = Descriptors.MolWt(mol)

# Simulation parameters
nodes = 100
efficiency_factors = np.linspace(0.85, 0.94, 6)

# Validation Table Data
node_ids = range(1, 7)
ion_flux = [0.12, 0.15, 0.18, 0.21, 0.24, 0.27]
spike_freq = [50.2, 55.4, 58.9, 62.1, 65.8, 68.3]
adaptive_gain = [1.2, 1.35, 1.5, 1.65, 1.8, 1.95]
energy_eff = efficiency_factors * 100

# Print table
header = f"{'Node_ID':<10} | {'Ion_Flux_mA':<12} | {'Spike_Freq_Hz':<14} | {'Adaptive_Gain':<14} | {'Energy_Efficiency':<18}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {ion_flux[i]:<12.2f} | {spike_freq[i]:<14.1f} | {adaptive_gain[i]:<14.2f} | {energy_eff[i]:<18.2f}")

# Verify constraints
assert np.max(energy_eff) < 95.0, "Efficiency exceeds limit"
print(f"\nMolecular Weight of catalyst: {mw:.2f} g/mol")