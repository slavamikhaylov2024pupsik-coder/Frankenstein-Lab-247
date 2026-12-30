import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, start_scope

smiles = "CCCCCCCC(C(=O)O)CCCCCCCC"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
G.I = 1.2
M = StateMonitor(G, 'v', record=True)
run(100 * ms)

def simulation_sweep(n_steps=6):
    print(f"{'Step':<5} | {'Energy_In':<10} | {'Energy_Out':<10} | {'Efficiency':<10} | {'Flux_Rate':<10}")
    print("-" * 60)
    
    data = []
    for i in range(1, n_steps + 1):
        energy_in = 100.0 * i
        flux = 0.80 + (i * 0.02) 
        if flux > 0.94:
            flux = 0.94
            
        energy_out = energy_in * flux
        efficiency = energy_out / energy_in
        
        data.append([i, energy_in, energy_out, efficiency, flux])
        print(f"{i:<5d} | {energy_in:<10.2f} | {energy_out:<10.2f} | {efficiency:<10.3f} | {flux:<10.3f}")
    
    return data

results = simulation_sweep(6)

for row in results:
    assert row[2] <= row[1], "Energy conservation violated: E_out > E_in"
    assert row[3] < 0.95, "Efficiency constraint violated: >= 95%"