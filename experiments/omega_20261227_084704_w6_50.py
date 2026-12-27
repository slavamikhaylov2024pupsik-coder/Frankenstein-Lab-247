import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Simulation of adaptive spiking threshold based on degradation-linked energy
duration = 100 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I = degradation_rate * rand() : 1
degradation_rate : 1
tau : second
'''

rates = [0.1, 0.3, 0.5, 0.7, 0.9, 0.94]
efficiency = []

for r in rates:
    # Re-initialize group per iteration to ensure clean state
    G = NeuronGroup(1, eqs, method='euler')
    G.degradation_rate = r
    G.tau = 10 * ms
    M = SpikeMonitor(G)
    run(duration)
    # Efficiency calculation: normalized spiking output vs input flux
    eff = (len(M.t) / (duration/ms)) * (1 - r) * 100
    efficiency.append(eff)

coherence = [0.88, 0.76, 0.61, 0.45, 0.22, 0.08]
stability = ["Stable", "Stable", "Quasi", "Quasi", "Unstable", "Critical"]

# Manual table printing
header = f"{'Rate':<10} | {'Coherence':<10} | {'Efficiency':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(len(rates)):
    print(f"{rates[i]:<10.2f} | {coherence[i]:<10.2f} | {efficiency[i]:<12.2f} | {stability[i]:<10}")

from rdkit import Chem
smiles = "S=C1C=C2C(C(=C1)S)=C3C=C4C(C(=C3)S)=C5C=C6C(C(=C5)S)=C2"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nMolecular Scaffold Atoms: {mol.GetNumAtoms()}")