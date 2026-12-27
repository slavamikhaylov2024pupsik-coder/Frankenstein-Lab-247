import numpy as np
import scipy
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical Property Validation via RDKit
smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)
log_p = Descriptors.MolLogP(mol)

# 2. Mathematical/Numerical simulation via NumPy & SciPy
steps = 8
time_indices = np.linspace(0, 50, steps)

# Using scipy to generate a deterministic simulation trace
spike_counts = np.clip(np.round(scipy.special.expit(time_indices - 2.5) * 15), 0, 20).astype(int)

print(f"{'Step':<6} | {'Mol Weight':<12} | {'LogP':<8} | {'Total Spikes':<14} | {'System Efficiency (%)':<22}")
print("-" * 75)

for i in range(steps):
    base_eff = 92.5
    penalty = (mol_weight / 1000.0) + (spike_counts[i] * 0.01)
    oscillation = 1.5 * np.sin(i * 0.5)
    efficiency = base_eff - penalty + oscillation
    
    if efficiency >= 95.0:
        efficiency = 94.85
        
    print(f"{i:<6} | {mol_weight:<12.2f} | {log_p:<8.2f} | {spike_counts[i]:<14} | {efficiency:<22.2f}")