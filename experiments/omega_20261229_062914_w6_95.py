import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Validation (SMILES of Sulfonated Azo Dye from D3)
smiles = "Nc1ccc(S(=O)(=O)O)cc1N=Nc2ccccc2"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Node Simulation (Brian2 mimicking extremophile membrane dynamics)
start_scope()
eqs = '''
dv/dt = (params - v) / (10 * ms) : 1
params : 1
'''
group = NeuronGroup(5, eqs, method='exact')
group.params = 'i * 0.2'
run(50 * ms)

# 3. Results Table Generation
print("ID | Molecule_MW | LogP | Spike_Param | Status")
print("-" * 45)
for i in range(5):
    print(f"{i}  | {mw:.2f}      | {logp:.2f} | {group.params[i]:.2f}        | Active")