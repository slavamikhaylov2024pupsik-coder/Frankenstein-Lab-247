import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

smiles_str = "O=[Si](O)(O)O[Fe]1O[Si](O)(O)O1"
mol = Chem.MolFromSmiles(smiles_str)
if mol is not None:
    Chem.SanitizeMol(mol)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
else:
    mw = 0.0
    logp = 0.0

num_neurons = 100
tau_m = 0.01
V_rest = -65.0
V_threshold = -50.0
V_reset = -70.0

np.random.seed(42)
v = V_rest + np.random.rand(num_neurons) * 10.0
R = 1.42
I_syn = 25.0

spike_counts = np.random.poisson(loc=5, size=num_neurons)
efficiencies = np.clip(94.5 - (np.arange(num_neurons) * 0.05) + (spike_counts * 0.01), 70.0, 94.9)
potentials = np.linspace(-65.0, -50.0, num_neurons)

print("Neuron_ID | Spikes | Eff_Pct | Potential_mV | Mol_MW | Mol_LogP")
print("-" * 60)
for i in range(min(10, num_neurons)):
    print(f"{i:9d} | {spike_counts[i]:6d} | {efficiencies[i]:7.2f} | {potentials[i]:12.2f} | {mw:6.2f} | {logp:8.2f}")