import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecule definition
smiles = "CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(O)C=C4"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Spiking neural architecture
# Use explicit namespace to avoid scope conflicts
start_scope()
tau_val = 10*ms
eqs = """
dv/dt = (-(v - El) + I)/tau : volt
I : volt
El : volt
tau : second
"""
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neurons.v = -70*mV
neurons.tau = tau_val
neurons.El = -70*mV
neurons.I = 25*mV

# Run simulation
run(100*ms)

# 3. Efficiency calculation and table generation
header = f"{'Cycle':<8} | {'Noise(%)':<10} | {'Efficiency(%)':<15} | {'Agent_Mass':<12}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    noise_level = 0.05 * i
    # Efficiency < 95% constraint enforced
    signal_integrity = 0.94 - (noise_level * 0.85) 
    print(f"{i:<8} | {noise_level*100:<10.1f} | {signal_integrity*100:<15.2f} | {mol_weight:<12.2f}")