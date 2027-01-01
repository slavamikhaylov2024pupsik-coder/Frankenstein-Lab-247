import numpy as np
import scipy as sp
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system(n_steps=6):
    facade_efficiency = 0.85
    magnetic_field_density = np.linspace(1e-6, 1e-4, n_steps)
    
    mol = Chem.MolFromSmiles('CCN(CC)C1=CC=C2C(=C1)C(CN2)C')
    mw = Descriptors.MolWt(mol)
    
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(2, eqs, threshold='v>1', reset='v=0')
    G.I = [0.5, 0.6]
    
    results = []
    for m in magnetic_field_density:
        E_in = m * 1000 
        E_out = E_in * facade_efficiency * 0.9 
        
        stability = (E_out / mw) * 1e4
        active_flag = 1 if stability > 0.05 else 0
        results.append([m, E_in, E_out, mw, stability, active_flag])
        
    return np.array(results)

data = simulate_system()

print(f"{'B_field':<12} {'E_in':<12} {'E_out':<12} {'Mol_Weight':<12} {'Stability':<12} {'Active':<10}")
print("-" * 72)
for row in data:
    print(f"{row[0]:<12.5f} {row[1]:<12.5f} {row[2]:<12.5f} {row[3]:<12.2f} {row[4]:<12.5f} {int(row[5]):<10d}")

assert (data[:, 2] <= data[:, 1]).all(), "Energy conservation violated"
assert (data[:, 2] / data[:, 1] < 0.95).all(), "Efficiency constraint violated"