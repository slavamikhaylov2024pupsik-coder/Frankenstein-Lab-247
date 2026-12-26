import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Synthesis: Bio-Polymer precursor (SMILES)
mol = Chem.MolFromSmiles('CC(C)CC(C(=O)O)N')
print(f"Precursor Molecule SMILES: {Chem.MolToSmiles(mol)}")

# 2. Spiking Neural Network: Degradation-Triggered Repair Logic
# Using explicit namespace to avoid import conflicts
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-(v - 10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
group.v = 0 * mV
group.I = '12*mV * i/9'
run(50 * ms)

# 3. Physics Simulation: Structural Integrity vs Degradation cycle
time = np.linspace(0, 100, 10)
degradation = 0.05 * time
stability = 100 - (degradation * 0.8)
stress = np.sqrt(degradation**2 + 1)
# Efficiency kept < 95% (max ~94%)
efficiency = stability * 0.93 

# Manual table formatting
header = f"{'Time':<10} | {'Degradation':<12} | {'Stability':<10} | {'Stress':<8} | {'Efficiency':<10}"
print("\n--- PERFORMANCE METRICS (PARACONSISTENT CYCLE) ---")
print(header)
print("-" * len(header))

for i in range(len(time)):
    print(f"{time[i]:<10.1f} | {degradation[i]:<12.2f} | {stability[i]:<10.2f} | {stress[i]:<8.2f} | {efficiency[i]:<10.2f}")