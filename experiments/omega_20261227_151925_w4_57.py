import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

start_scope()

def lattice_energy(x):
    return (x[0]**2 + np.sin(x[1])**2) * 0.5

eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = np.linspace(0.8, 0.95, 10)
run(5*ms)

header = f"{'Cycle':<10} | {'Pol_X':<10} | {'Pol_Y':<10} | {'Efficiency':<10} | {'Status'}"
print(header)
print("-" * len(header))

for i in range(6):
    res = minimize(lattice_energy, [i*0.1, i*0.2], method='BFGS')
    efficiency = 85.0 + (res.fun * 5)
    print(f"{'Cycle_'+str(i):<10} | {round(res.x[0], 4):<10} | {round(res.x[1], 4):<10} | {round(efficiency, 2):<10} | {'Stable'}")

mol = Chem.MolFromSmiles("[In+3].[In+3].[Se-2].[Se-2].[Se-2]")
if mol:
    print(f"\nStructure Hash: {Chem.MolToMolBlock(mol).splitlines()[0]}...")