import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, run, start_scope

# Fix Brian2 initialization issues by disabling code generation cache
prefs.codegen.target = 'numpy'

def degradation_cycle(stiffness, degradation_rate):
    energy_yield = stiffness * degradation_rate * 0.85
    new_stiffness = stiffness * (1 - degradation_rate) + (energy_yield * 0.1)
    return new_stiffness, energy_yield

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = [0.1, 0.5, 0.9, 1.2, 1.5]
run(1*ms)

stiffness = 100.0
results = []
for i in range(6):
    stiffness, energy = degradation_cycle(stiffness, 0.12)
    results.append([i, round(stiffness, 2), round(energy, 2), round((energy/100)*100, 2)])

header = f"{'Cycle':<8} | {'Rigidity':<12} | {'Yield':<10} | {'Efficiency %':<12}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<12}")

smiles = "CCCCCCCCCCCCCCCC(=O)O"
mol = Chem.MolFromSmiles(smiles)
print(f"\nMolecular Signature: {Chem.MolToMolBlock(mol)}")