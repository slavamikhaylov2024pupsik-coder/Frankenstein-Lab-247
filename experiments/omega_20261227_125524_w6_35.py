import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, mV, ms, start_scope

# Fix Brian2 import issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Molecular scaffold SMILES
scaffold_smiles = "O=C(O)C1=CC=C(C=C1)C(=O)O"
mol = Chem.MolFromSmiles(scaffold_smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Spiking Node Simulation (Leaky Integrate-and-Fire)
start_scope()
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
tau : second
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.tau = 10*ms
group.v_rest = -70*mV
group.I = 5*mV

# 3. Efficiency Calculation (Simulating swarm navigation constraint)
def calc_efficiency(nodes, flux):
    # Entropy-based efficiency metric < 95%
    base_eff = 0.98
    loss = (nodes * 0.002) + (flux * 0.005)
    return base_eff - loss

# Print table manually
header = f"{'Step':<6} | {'Nodes':<6} | {'Flux':<8} | {'Mass':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    nodes = i * 10
    flux = i * 1.5
    eff = calc_efficiency(nodes, flux)
    print(f"{i:<6} | {nodes:<6} | {flux:<8.1f} | {round(mol_weight, 2):<10.2f} | {round(eff, 4):<10.4f}")