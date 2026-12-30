import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import k, e

def validate_system(input_energy, efficiency):
    # Efficiency strictly < 0.95, energy conservation E_out <= E_in
    eff = min(efficiency, 0.94)
    output = input_energy * eff
    return output, input_energy - output

# Molecule: Optimized conductive scaffold
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C(=O)O')
mw = Descriptors.MolWt(mol)

# Simulation parameters
tau = 20.0
v_rest = -70.0
threshold = -50.0

# Data Sweep (Printing 6 rows with 6 columns each)
header = f"{'Input_J':<10} | {'Efficiency':<10} | {'Output_J':<10} | {'Flux_Rate':<10} | {'Entropy_J':<10} | {'State_Val':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    in_e = float(i * 100)
    eff = 0.85 + (i * 0.01)
    out_e, entropy = validate_system(in_e, eff)
    flux = (out_e / tau) * (mw / 100)
    state = v_rest + (i * 2.5)
    
    print(f"{in_e:<10.1f} | {eff:<10.2f} | {out_e:<10.1f} | {flux:<10.2f} | {entropy:<10.1f} | {state:<10.1f}")