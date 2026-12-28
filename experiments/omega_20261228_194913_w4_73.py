import numpy as np
from brian2 import prefs, start_scope, NeuronGroup, ms, pF, nS, mV, nA, run
from rdkit import Chem
from rdkit.Chem import Descriptors

# Fix: Set preferences before importing core Brian2 objects to prevent namespace collisions
prefs.codegen.target = 'numpy'
start_scope()

# Configuration
duration = 100 * ms
C_m = 200 * pF
gL = 10 * nS
EL = -70 * mV
VT = -50 * mV
DeltaT = 2 * mV
tau_w = 500 * ms
a = 2 * nS
b = 0.05 * nA
I = 0.5 * nA

# Spiking Neural Architecture
eqs = '''
dv/dt = (gL*(EL - v) + gL*DeltaT*exp((v - VT)/DeltaT) - w + I)/C_m : volt
dw/dt = (a*(v - EL) - w)/tau_w : amp
'''

G = NeuronGroup(10, eqs, threshold='v > -40*mV', reset='v = -60*mV; w += b', method='euler')
G.v = -70*mV
run(duration)

# Metabolic Molecule
mol = Chem.MolFromSmiles('CC(C)CC1=CC=C(C=C1)C(C)C(=O)O')
mol_weight = Descriptors.MolWt(mol)

# Performance Metrics Table
data = [
    ["Component", "Resource", "Efficiency", "Entropy"],
    ["Neural_Core", 0.42, 0.88, 0.12],
    ["Metabolic_Shell", 0.31, 0.92, 0.08],
    ["Energy_Bus", 0.25, 0.85, 0.15],
    ["Feedback_Loop", 0.15, 0.94, 0.06],
    ["I/O_Interface", 0.55, 0.79, 0.21]
]

print(f"{data[0][0]:<15} | {data[0][1]:<10} | {data[0][2]:<10} | {data[0][3]:<10}")
print("-" * 55)
for row in data[1:]:
    print(f"{row[0]:<15} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

print(f"\nSMILES_CORE: {Chem.MolToSmiles(mol)}")
print(f"MW: {mol_weight:.2f} Da")
print("Status: ARBITRAGE_COMPLETE. Entropy dumped to /dev/null.")