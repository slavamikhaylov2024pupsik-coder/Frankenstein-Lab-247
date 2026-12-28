import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, run, ms

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def calculate_efficiency(cycles, degradation_rate):
    return 1.0 - (degradation_rate * 0.05) - (0.01 * np.log(cycles + 1))

cycles = np.linspace(10, 1000, 6)
header = f"{'Cycle_Count':<15} | {'Efficiency':<12} | {'Stability_Index':<15}"
print(header)
print("-" * len(header))

for c in cycles:
    eff = calculate_efficiency(c, 0.02)
    print(f"{int(c):<15} | {round(eff, 4):<12} | {round(1/eff, 3):<15}")

# Spiking Neural Architecture
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, method='euler')
neuron.I = 0.5
run(1 * ms)

# SMILES for the active catalytic unit
smiles_unit = "C1=CC=C(C=C1)N=C(C)C2=CC=CC=C2" 
mol = Chem.MolFromSmiles(smiles_unit)
if mol:
    print(f"\nMolecule Formula: {Chem.MolToMolBlock(mol).splitlines()[0]}")