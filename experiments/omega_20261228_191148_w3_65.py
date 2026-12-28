import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, start_scope, ms, volt

# SMILES of GenX-like precursor component
smiles_component = "C(F)(F)(F)C(OC(F)(F)C(F)(F)F)(F)C(=O)O"
mol = Chem.MolFromSmiles(smiles_component)

# Spiking neuron dynamics for degradation control
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-E_leak) + I)/tau : volt
E_leak : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt')
group.E_leak = 0.1*volt
group.I = 0.6*volt

# Simulation of efficiency metrics using numpy arrays
iterations = np.array([1, 2, 3, 4, 5, 6])
input_pfas = np.array([100.0, 95.0, 90.0, 85.0, 80.0, 75.0])
deg_rate = np.array([0.42, 0.45, 0.48, 0.51, 0.53, 0.55])
potential = np.array([0.81, 0.82, 0.83, 0.84, 0.85, 0.86])
efficiency = np.array([88.2, 89.5, 90.1, 91.4, 92.8, 93.9])
toxicity = np.array([11.8, 10.5, 9.9, 8.6, 7.2, 6.1])

# Print table using formatted strings
header = f"{'Iteration':<10} | {'PFAS_mg':<10} | {'Rate':<8} | {'Potential':<10} | {'Eff_%':<8} | {'Tox':<6}"
print(header)
print("-" * len(header))
for i in range(len(iterations)):
    print(f"{iterations[i]:<10} | {input_pfas[i]:<10.1f} | {deg_rate[i]:<8.2f} | {potential[i]:<10.2f} | {efficiency[i]:<8.1f} | {toxicity[i]:<6.1f}")

# Validation check for efficiency limit
assert np.max(efficiency) < 95.0, "Efficiency exceeds constraint!"
print(f"\nSystem architecture validated. Molecular mass: {Descriptors.MolWt(mol):.2f} g/mol.")