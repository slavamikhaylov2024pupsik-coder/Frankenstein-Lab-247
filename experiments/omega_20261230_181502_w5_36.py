import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, run, ms, mV, Hz, start_scope

def simulate_entropy_cycle(cycles=7):
    results = []
    e_in = 100.0
    
    for i in range(cycles):
        efficiency = np.random.uniform(0.75, 0.90)
        e_out = e_in * efficiency
        
        if e_out > e_in:
            e_out = e_in * 0.94
            efficiency = 0.94
            
        degradation = 1.0 - efficiency
        results.append([i + 1, e_in, e_out, efficiency, degradation])
        
        e_in = e_out + 15.0 
        
    return results

def print_table(data):
    print(f"{'Cycle':<8} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Eff':<8} | {'Degradation'}")
    print("-" * 65)
    for row in data:
        print(f"{int(row[0]):<8} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<8.3f} | {row[4]:.4f}")

monomer = "CC(O)CC=C"
mol = Chem.MolFromSmiles(monomer)
mw = Descriptors.MolWt(mol)

data = simulate_entropy_cycle(7)
print_table(data)

start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-(v + 70*mV) + 10*mV) / tau : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
run(50 * ms)

print(f"\nSimulation complete. Molecular weight of monomer: {mw:.2f} g/mol")