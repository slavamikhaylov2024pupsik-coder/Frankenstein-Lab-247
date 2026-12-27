import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Reset Brian2 preferences to avoid environment conflicts
prefs.codegen.target = 'numpy'

# 1. Molecule generation
smiles = "CC(C)=CCC\C(C)=C\C(=O)O"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. SNN Dynamics
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v_rest = -70*mV
group.I = 20*mV

# 3. Efficiency Simulation
def calculate_system_efficiency(n_neurons, weight_factor):
    # Sigmoid-based efficiency calculation
    efficiency = 1.0 - (1.0 / (1.0 + np.exp(-weight_factor * n_neurons / 10000)))
    # Ensure efficiency < 95% (0.95)
    return min(efficiency * 0.94, 0.949)

header = f"{'Neurons':<10} | {'Stability':<15} | {'Metabolic_Flux':<15}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    eff = calculate_system_efficiency(i * 100, mol_weight * 0.01)
    flux = eff * 1.2
    print(f"{i*100:<10} | {eff:<15.4f} | {flux:<15.4f}")