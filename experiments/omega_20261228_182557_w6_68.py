import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, NeuronGroup, run, start_scope

# Parameters: Degradation (D) and Resynthesis (R)
# Efficiency (Eta) = (R / D) * 100
cycle_steps = np.array([1, 2, 3, 4, 5, 6])
degradation_rate = np.array([0.92, 0.88, 0.85, 0.82, 0.80, 0.78])
resynthesis_rate = np.array([0.85, 0.81, 0.79, 0.76, 0.75, 0.73])
efficiency = (resynthesis_rate / degradation_rate) * 100

# Print table
header = f"{'Cycle':<10} | {'Degradation':<12} | {'Resynthesis':<12} | {'Stability %':<12}"
print(header)
print("-" * len(header))
for i in range(len(cycle_steps)):
    print(f"{cycle_steps[i]:<10} | {degradation_rate[i]:<12.2f} | {resynthesis_rate[i]:<12.2f} | {efficiency[i]:<12.2f}")

# Molecule specification
mol = Chem.MolFromSmiles('CC(C)CC(C)CC')
print(f"\nCore Monomer SMILES: {Chem.MolToSmiles(mol)}")

# Neural spike simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 1.2
run(50*ms)
print(f"Spiking events simulated for structural integrity control.")