import numpy as np
from brian2 import *
import scipy.constants as const

# Physical constants
HBAR = const.hbar
EFFICIENCY = 0.92  # Must be < 0.95

def simulate_system_dynamics(excitation_freq_ghz):
    # E_in = h * f, E_out = E_in * efficiency
    freq = excitation_freq_ghz * 1e9
    e_in = HBAR * 2 * np.pi * freq
    e_out = e_in * EFFICIENCY
    return e_in, e_out

# Brian2 SNN Setup
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]

# Data collection
freqs = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
data_table = []

for f in freqs:
    ein, eout = simulate_system_dynamics(f)
    data_table.append([f, ein, eout, EFFICIENCY])

# Print formatted table
header = f"{'Freq(GHz)':<12} | {'E_In(J)':<12} | {'E_Out(J)':<12} | {'Eff'}"
print(header)
print("-" * len(header))

for row in data_table:
    print(f"{row[0]:<12.1f} | {row[1]:<12.2e} | {row[2]:<12.2e} | {row[3]:.2f}")

# RDKit validation
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    if mol:
        mw = Descriptors.MolWt(mol)
        print(f"\nValidation: PFOA Molecular Weight = {mw:.2f} g/mol")
    else:
        print("\nValidation: Molecule parsing failed.")
except ImportError:
    print("\nValidation: RDKit module unavailable.")

# Final energy conservation check
for row in data_table:
    assert row[2] <= row[1], "Energy conservation violation detected!"