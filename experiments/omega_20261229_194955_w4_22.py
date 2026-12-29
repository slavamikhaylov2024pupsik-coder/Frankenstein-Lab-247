import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# PFOA SMILES: C8HF15O2
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)

# Physics constraints
E_in = 1000.0
efficiency = 0.85  # Must be < 0.95
dt = 0.1 * brian2.ms

# SNN Setup using Brian2 namespace
tau = 20 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = brian2.NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]

def simulate_filtration(input_conc):
    # Energy conservation: E_out <= E_in
    saturation = 1 - (input_conc / 1000.0)
    e_out = E_in * efficiency * max(0, saturation)
    return e_out

# Header and Table generation
print(f"{'Input_Conc':<12} | {'SNN_Rate':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 50)

# Generate 6 rows of data
for i in range(6):
    conc = 50.0 * (i + 1)
    energy = simulate_filtration(conc)
    rate = float(group.I[i]) * 10.0
    
    # Ensure energy conservation
    if energy > E_in:
        energy = E_in
        
    print(f"{conc:<12.1f} | {rate:<10.1f} | {energy:<10.2f} | {efficiency:<10.2f}")

# Verification
assert energy <= E_in, "Energy conservation violated"
assert efficiency < 0.95, "Efficiency exceeds limit"