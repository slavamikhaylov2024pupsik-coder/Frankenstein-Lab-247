import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# --- Molecular Core Verification (RDKit) ---
smiles_core = "CC1=CCC2C(C1)C2(C)C" # Sesquiterpene core analog
mol = Chem.MolFromSmiles(smiles_core)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# --- Physical Actuation & Efficiency Simulation ---
time_steps = np.linspace(0, 1.0, 10)
temperatures = 298.15 + 25.0 * time_steps # Kelvin
expansion_coeff = 1.2e-4 # 1/K
base_volume = 15.0 # cm^3
volumes = base_volume * (1.0 + expansion_coeff * (temperatures - 298.15))

# Efficiency calculation with simulated losses (< 95%)
efficiencies = 85.0 - 5.0 * (temperatures - 298.15) / 25.0 + np.random.normal(0, 0.5, len(time_steps))
efficiencies = np.clip(efficiencies, 70.0, 94.5)

# --- Results Table ---
print("Step | Temp (K) | Vol (cm^3) | Mol.Wt | LogP | Efficiency (%)")
print("-" * 60)
for i in range(len(time_steps)):
    print(f"{i+1:4d} | {temperatures[i]:8.2f} | {volumes[i]:10.3f} | {mol_weight:6.2f} | {logp:4.2f} | {efficiencies[i]:14.2f}")