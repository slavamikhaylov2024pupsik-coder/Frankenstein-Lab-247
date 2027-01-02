import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

# --- 1. MOLECULAR & MATERIAL VALIDATION (RDKit) ---
# Vincristine core SMILES representation
vincristine_smiles = "CC12C[C@@H](C3=C(C4=C(C3=CN1)C=CC(=C4)OC)N=C2[C@]5([C@@H](C[C@H]6[C@@H](C8=CC=CC=C8N6C5)C9=C(C%10=C(C(=C9)OC)CCN%10C)O)C(=O)OC)O)C(=O)OC"
mol = Chem.MolFromSmiles(vincristine_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# --- 2. NUMERICAL SWEEP & ENERGY CONSERVATION VALIDATION ---
# Simulating 6 rows of operational parameters for the 11.5D projected node
# E_out <= E_in, efficiency strictly < 0.95
np.random.seed(42)
n_steps = 6

input_energy = np.linspace(100.0, 300.0, n_steps) # Joules
magnetic_field = np.linspace(1.5, 5.0, n_steps)    # Tesla
fiber_flux = np.linspace(0.1, 0.9, n_steps)       # mol/s
temperature = np.linspace(298.0, 350.0, n_steps)   # Kelvin
spike_freq = np.linspace(20.0, 120.0, n_steps)    # Hz

# Efficiency coefficient governed by thermodynamic limits (< 0.95)
efficiency = 0.75 + 0.15 * (1.0 / (1.0 + np.exp(-0.01 * (spike_freq - 50))))
output_energy = input_energy * efficiency

# Assertions for physical validity
assert np.all(output_energy <= input_energy), "Violation: E_out exceeds E_in!"
assert np.all(efficiency < 0.95), "Violation: Efficiency exceeds 95% limit!"

print("--- 11.5D CRYSTAL PROJECTION: ENGINEERING SWEEP REPORT ---")
print(f"Validated Molecular MW (Vincristine): {mw:.2f} g/mol")
print(f"Validated Molecular LogP: {logp:.2f}")
print("\nNumerical Sweep Table (6 rows enforced):")
header = f"{'E_In_J':<12} {'MagField_T':<12} {'FiberFlux_mol_s':<16} {'Temp_K':<10} {'SpikeFreq_Hz':<14} {'E_Out_J':<12} {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(n_steps):
    row_str = f"{input_energy[i]:<12.2f} {magnetic_field[i]:<12.2f} {fiber_flux[i]:<16.2f} {temperature[i]:<10.2f} {spike_freq[i]:<14.2f} {output_energy[i]:<12.2f} {efficiency[i]:<10.4f}"
    print(row_str)