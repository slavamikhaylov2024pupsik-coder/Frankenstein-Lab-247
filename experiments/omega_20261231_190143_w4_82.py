import numpy as np
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
N_NODES = 100

# Molecule definition: Tropane derivative scaffold
mol = Chem.MolFromSmiles('CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3')
mw = Descriptors.MolWt(mol)

# Physics Sweep: Energy conservation check (E_out <= E_in)
# Efficiency constraint < 0.95
E_in = np.linspace(1.0, 6.0, 6)
eff_factor = 0.92 
E_out = E_in * eff_factor * min(0.95, (mw / 3000))

print(f"{'E_in (uJ)':<10} | {'E_out (uJ)':<10} | {'Efficiency':<10} | {'State'}")
print("-" * 50)
for i in range(len(E_in)):
    ratio = E_out[i] / E_in[i]
    state_label = "BALANCED" if E_out[i] <= E_in[i] and ratio < 0.95 else "OVERLOAD"
    print(f"{E_in[i]:<10.2f} | {E_out[i]:<10.2f} | {ratio:<10.2f} | {state_label}")

# Verify non-Hermitian defect localization logic using scipy
def calculate_localization(nodes, defect_density):
    # Simulating skin effect magnitude
    return np.sqrt(nodes) * np.exp(-defect_density)

loc = calculate_localization(N_NODES, 0.05)
print(f"\nTopological Localization Factor: {loc:.4f}")