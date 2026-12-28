import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, NeuronGroup, start_scope

def simulate_cycle(fluences, sensitivity=0.85):
    data = []
    for f in fluences:
        nv_density = f * 1e-17
        stiffness = 1.0 - (0.15 * np.exp(-nv_density))
        efficiency = stiffness * sensitivity * 100
        data.append([f, nv_density, stiffness, efficiency])
    return data

fluences = [1e13, 2e13, 4e13, 8e13, 16e13, 32e13]
results = simulate_cycle(fluences)

header = f"{'Fluence':<15} | {'NV_Density':<12} | {'Stiffness':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<15.1e} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.2f}")

polymer_smiles = "C(COCCO)OCC(O)CN1C=NC=N1" 
mol = Chem.MolFromSmiles(polymer_smiles)
print(f"\nSMILES Validation: {Chem.MolToSmiles(mol)}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (1 - v)/tau + 0.1*brian2.xi : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
print("\nNeural Controller Spikes Initialized: Success")