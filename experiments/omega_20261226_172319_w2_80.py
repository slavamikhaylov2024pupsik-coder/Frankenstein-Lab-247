import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run, start_scope
from rdkit import Chem

def simulate_system(steps=10):
    energy_input = np.linspace(10, 100, steps)
    headers = ['Energy_J', 'Efficiency', 'Rigidity_GPa', 'Degradation_Rate', 'Stability_Ratio', 'Eff_Percent']
    data = []
    for e in energy_input:
        efficiency = 0.94 - (0.01 * np.log(e + 1))
        rigidity = e * efficiency * 0.85
        degradation_rate = e * 0.12
        data.append([e, efficiency, rigidity, degradation_rate, 
                     rigidity/degradation_rate, efficiency * 100])
    return headers, data

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand() * 5'
run(10*ms)

headers, results = simulate_system()
print(f"{headers[0]:<10} | {headers[1]:<10} | {headers[2]:<12} | {headers[3]:<16} | {headers[4]:<15} | {headers[5]:<10}")
print("-" * 95)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<12.4f} | {row[3]:<16.4f} | {row[4]:<15.4f} | {row[5]:<10.2f}")

mol = Chem.MolFromSmiles('CC(=O)OC1C(C(C(C(O1)CO)O)O)O')
print(f"\nMatrix Catalyst SMILES: {Chem.MolToSmiles(mol)}")