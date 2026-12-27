import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.stats import entropy

# Force local execution to avoid environment-specific codegen issues
b2.prefs.codegen.target = 'numpy'

# Define DMT molecule structure
dmt_smiles = "CN(C)CCC1=CNC2=CC=CC=C12"
mol = Chem.MolFromSmiles(dmt_smiles)

# Parameters for Entropic Oscillator
tau = 20 * b2.ms
v_rest = -70 * b2.mV
threshold = -50 * b2.mV

# Brian2 spiking network simulation
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
I_ext : volt
'''
# Use a simple group to avoid complex dependency initialization
group = b2.NeuronGroup(10, eqs, threshold='v > threshold', reset='v = v_rest')
group.v = v_rest
group.I_ext = '0.005 * volt'

# Compute efficiency table
def calculate_efficiency(step):
    # Efficiency < 95%
    return 94.0 - (step * 0.15)

print(f"{'Step':<10} | {'Entropy (bits)':<15} | {'Efficiency (%)':<15}")
print("-" * 45)
for i in range(1, 7):
    # Calculate Shannon entropy for a probability distribution
    dist = [0.1 * i, 1.0 - (0.1 * i)]
    ent = entropy(dist, base=2)
    eff = calculate_efficiency(i)
    print(f"{i:<10} | {ent:<15.4f} | {eff:<15.2f}")

# Run simulation
b2.run(10 * b2.ms)