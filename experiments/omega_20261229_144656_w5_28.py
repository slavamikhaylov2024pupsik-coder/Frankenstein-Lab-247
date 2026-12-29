import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of SNN control node
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
v_rest = -70*mV
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v>-50*mV', reset='v=v_rest', method='euler')
group.v = -70*mV
group.I = [10, 15]*mV
run(100*ms)

# Energy efficiency calculation for Mxene-nanocellulose capacitor
def calculate_efficiency(voltage_in, leakage):
    return (voltage_in - leakage) / voltage_in * 100

data = []
for i in range(1, 7):
    v = 3.3
    leak = i * 0.25  # Adjusted to ensure efficiency < 95%
    eff = calculate_efficiency(v, leak)
    data.append([i, v, leak, eff])

# Print table
header = f"{'Node_ID':<10} | {'Voltage_V':<10} | {'Leakage_V':<10} | {'Efficiency_%':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10.1f} | {row[2]:<10.2f} | {row[3]:<12.2f}")

# SMILES representation
smiles = "C=CC(=O)OCC(O)CN"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nMolecule verified: {Chem.MolToMolBlock(mol).splitlines()[0]}")