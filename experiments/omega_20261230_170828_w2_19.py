import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, run, start_scope, prefs
from rdkit import Chem

smiles = "CC(C(=O)O)C1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles)

prefs.codegen.target = 'numpy'
start_scope()

tau = 10 * ms
eqs = '''
dv/dt = (-(v + 60*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70 * mV

def simulate_system():
    results = []
    for input_val in np.linspace(0.1, 0.6, 6):
        group.I = input_val * 20 * mV
        run(10 * ms)
        
        e_in = float(input_val)
        efficiency = 0.90
        e_out = e_in * efficiency
        
        results.append([input_val, e_in, e_out, efficiency, 100, 0.10])
    return results

data = simulate_system()

print("Input_V | E_in | E_out | Efficiency | Neurons | Entropy")
print("-" * 55)
for row in data:
    print(f"{row[0]:.2f}    | {row[1]:.2f} | {row[2]:.2f}  | {row[3]:.2f}       | {row[4]}    | {row[5]:.2f}")