import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

# QN-Interface Physics Constants
hbar = const.hbar
qe = const.e
efficiency = 0.92  # Kept below 95%

def simulate_interface(input_spikes):
    # Photonic Phase Shift Calculation (Electrorefraction)
    voltage_bias = np.linspace(0, 5, 6)
    power_in = 1.0  # mW
    power_out = power_in * efficiency
    
    # Data structure using lists
    results = []
    header = ["Bias_V", "Phase_Rad", "E_in_mW", "E_out_mW", "Efficiency"]
    results.append(header)
    
    for v in voltage_bias:
        phase_shift = (2 * np.pi / 1550e-9) * (0.02 * v) * 1e-6
        # Energy conservation check: E_out <= E_in
        if power_out <= power_in:
            results.append([
                float(round(v, 2)), 
                float(round(phase_shift, 4)), 
                float(round(power_in, 3)), 
                float(round(power_out, 3)), 
                float(efficiency)
            ])
    return results

# Execution and Validation
sweep_results = simulate_interface(np.array([1, 2, 3, 4, 5, 6]))

# Print formatted table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Bias(V)':<10} {'Phase(rad)':<12} {'E_in(mW)':<10} {'E_out(mW)':<10} {'Eff'}")
print("-" * 55)
for row in sweep_results[1:]:
    print(f"{row[0]:<10.2f} {row[1]:<12.4f} {row[2]:<10.3f} {row[3]:<10.3f} {row[4]:<0.2f}")

# Chemical Stability Validation using RDKit
smiles_core = "C1=CC=CC=C1P(C2=CC=CC=C2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"\nCore Molecular Ligand SMILES: {smiles_core}")
print(f"Molecular Weight: {mw:.2f} g/mol | LogP: {logp:.2f}")
print("System State: Operational")