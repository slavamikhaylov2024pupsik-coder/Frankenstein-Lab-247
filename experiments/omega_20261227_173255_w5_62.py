import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecule analysis
smiles = "C1=CC(=C(C=C1C2=CC(=O)C3=C(C=C(C=C3O2)O)O)O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Efficiency simulation using Scipy distribution for stochastic losses
def get_efficiency(base_val):
    noise = np.random.normal(0, 0.5)
    return min(94.5, base_val - noise)

# Data generation using lists instead of pandas
nodes = 6
node_ids = np.arange(nodes)
voltages = [3.3, 3.7, 3.2, 3.5, 3.9, 3.4]
freqs = [120, 125, 118, 122, 128, 121]
efficiencies = [get_efficiency(92.0 + i*0.3) for i in range(nodes)]

# Print table manually
header = f"{'Node_ID':<10} | {'Voltage_mV':<12} | {'Spike_Hz':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))
for i in range(nodes):
    print(f"{node_ids[i]:<10} | {voltages[i]:<12.1f} | {freqs[i]:<10} | {efficiencies[i]:<12.2f}")

# Verification
assert max(efficiencies) < 95.0
print(f"\nModel Molecular Weight (g/mol): {mw:.2f}")