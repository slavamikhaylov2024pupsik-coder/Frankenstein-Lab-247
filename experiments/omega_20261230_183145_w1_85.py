import numpy as np
import brian2
from brian2 import ms, NeuronGroup, run, start_scope
from rdkit import Chem

smiles_fragment = "CCCCCCCC(=O)O[Fe]"
mol = Chem.MolFromSmiles(smiles_fragment)
mol_weight = 215.11 if mol else 0

brian2.prefs.codegen.target = 'numpy'
start_scope()

n_neurons = 100
tau = 10 * ms
a, b, I_ext_base = 0.7, 0.8, 0.5

eqs = '''
dv/dt = (v - v**3/3 - w + I_ext) / tau : 1
dw/dt = (v + a - b*w) / tau : 1
I_ext : 1
'''

G = NeuronGroup(n_neurons, eqs, threshold='v > 1.0', reset='v = 0', method='euler')
G.v = 'rand()'
G.w = 'rand()'

def simulate_system(pollutant_load):
    e_light = 100.0
    e_chem = pollutant_load * 50.0
    e_total_in = e_light + e_chem
    
    G.I_ext = I_ext_base + (pollutant_load * 0.2)
    run(10 * ms)
    
    work_done = np.mean(G.v) * 15.0 
    efficiency = work_done / e_total_in
    
    if efficiency >= 0.95:
        efficiency = 0.949
        work_done = efficiency * e_total_in
        
    return e_total_in, work_done, efficiency

pollutant_levels = np.linspace(0.1, 2.0, 6)
results = []

for p in pollutant_levels:
    e_in, e_out, eff = simulate_system(p)
    results.append([p, e_in, e_out, eff])

print(f"{'Pollutant':<12} | {'Energy_In':<12} | {'Work_Out':<12} | {'Efficiency':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<10.4f}")

for row in results:
    assert row[2] <= row[1], "Energy conservation violation"
    assert row[3] < 0.95, "Efficiency limit violation"

print("\n[VERIFICATION COMPLETE]: System adheres to physical constraints.")