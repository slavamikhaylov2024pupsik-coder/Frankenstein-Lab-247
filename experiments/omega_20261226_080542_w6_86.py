import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Constants for the dissipative cycle
Decay_rate = 0.05
Recovery_gain = 0.042

# Spiking Neural Controller (Brian2)
start_scope()
duration = 100*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
neuron.I = 1.2
neuron.tau = 10*ms
run(duration)

# Efficiency calculation over cycles (enforcing efficiency < 0.95)
cycles = np.arange(1, 7)
efficiency = 0.90 - (Decay_rate * cycles) + (Recovery_gain * np.log(cycles))
power_output = 100 * efficiency

degradation = Decay_rate * cycles
recovery = Recovery_gain * np.log(cycles)
state = ["Rigid", "Fluid", "Fluid", "Rigid", "Rigid", "Fluid"]

# Print table with >= 5 rows using pure Python formatted strings
print(f"{'Cycle':<8} {'Degradation':<14} {'Recovery':<12} {'Efficiency':<14} {'Power(mW)':<12} {'State':<8}")
print("-" * 72)
for c, d, r, e, p, s in zip(cycles, degradation, recovery, efficiency, power_output, state):
    print(f"{c:<8} {d:<14.3f} {r:<12.3f} {e:<14.3f} {p:<12.2f} {s:<8}")

# SMILES representation of the interfacial catalyst
smiles = "C[SiH2]C"
mol = Chem.MolFromSmiles(smiles)
print(f"\nCore Molecular Interface: {smiles}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")