import numpy as np
from rdkit import Chem
from brian2 import ms

# Constants
EFFICIENCY_LIMIT = 0.949
E_INPUT = 5.0

def simulate_system_dynamics(bias_v):
    # Brian2-inspired dynamics simulation
    tau = 10 * ms
    # Gain model: Non-linear response constrained by energy conservation
    gain = np.tanh(bias_v * 0.5) * (1.0 / (1.0 + bias_v**2))
    
    # Ensure E_out <= E_in and efficiency < 95%
    raw_out = E_INPUT * gain
    energy_out = min(raw_out, E_INPUT * EFFICIENCY_LIMIT)
    
    return gain, energy_out

# Parameters for sweep
bias_range = np.linspace(0.1, 2.0, 6)

# Header for output
print(f"{'Bias':<10} | {'Gain':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 45)

for b in bias_range:
    gain, e_out = simulate_system_dynamics(b)
    eff = e_out / E_INPUT
    print(f"{b:<10.2f} | {gain:<10.4f} | {e_out:<10.4f} | {eff:<10.4f}")

# Molecular representation for the 11D-to-3D projection node
mol = Chem.MolFromSmiles('CC(C)CN1C(=O)C2=C(C1=O)C3=CC=CC=C3N2')
if mol:
    print("\nMolecular Blueprint (Partial Block):")
    # Ensure at least 6 rows of output
    mol_block = Chem.MolToMolBlock(mol).split('\n')
    for row in mol_block[:6]:
        print(row)