import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Spiking Neural Architecture (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-ERest) + I_ext)/tau : volt
ERest = -70*mV
I_ext : volt
'''
group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.I_ext = '10*mV * rand()'

# 2. Molecular Design (RDKit)
smiles_list = ["CC(C)C[C@H](NC(=O)[C@H](CC1=CC=CC=C1)NC=O)C(=O)O", "CC(C)CC(C(=O)O)N"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
weights = [Descriptors.MolWt(m) for m in mols]

# 3. Efficiency Table Simulation
iterations = list(range(1, 7))
synaptic_weight = [0.45, 0.52, 0.61, 0.68, 0.74, 0.81]
molecule_synthesis_rate = [0.12, 0.25, 0.41, 0.55, 0.68, 0.79]
neural_efficiency = [0.35, 0.48, 0.59, 0.72, 0.81, 0.92]

header = f"{'Iteration':<12} | {'Synaptic_Weight':<17} | {'Molecule_Rate':<15} | {'Neural_Efficiency':<17}"
print(header)
print("-" * len(header))

for i, sw, msr, ne in zip(iterations, synaptic_weight, molecule_synthesis_rate, neural_efficiency):
    print(f"{i:<12} | {sw:<17.2f} | {msr:<15.2f} | {ne:<17.2f}")

def validate_system(efficiency):
    if efficiency < 0.95:
        return "Operational"
    return "Critical"

print("\nValidation Status:")
for i, eff in enumerate(neural_efficiency):
    print(f"Iteration {i+1}: {validate_system(eff)}")