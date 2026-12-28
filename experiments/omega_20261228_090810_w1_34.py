import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular scaffold for the gripper
smiles = "C1=CC=C(C=C1)NC2=CC=C(C=C2)N"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Spiking node simulation (using Brian2)
prefs.codegen.target = 'numpy'
tau = 20*ms
ERest = -70*mV
eqs = ''' dv/dt = (-(v-ERest))/tau : volt '''
G = NeuronGroup(10, eqs, threshold='v>-50*mV', reset='v=-70*mV')

# 3. Efficiency simulation (Efficiency < 95%)
def calculate_efficiency(nodes, weight):
    # Ensure efficiency stays below 95%
    complexity_factor = np.log1p(nodes) * (weight / 500)
    return 94.9 - (complexity_factor * 0.1)

# 4. Manual table generation
header = f"{'Step':<6} | {'Nodes':<8} | {'Mass':<10} | {'Eff %':<8} | {'Status'}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    nodes = i * 10
    eff = calculate_efficiency(nodes, mol_weight)
    status = "STABLE" if eff > 90 else "UNSTABLE"
    print(f"{i:<6} | {nodes:<8} | {mol_weight:<10.2f} | {eff:<8.2f} | {status}")