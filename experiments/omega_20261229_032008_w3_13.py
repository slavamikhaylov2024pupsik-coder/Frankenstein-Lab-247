import numpy as np
import os
os.environ['BRIAN_SETUP_EXEC_PATH'] = '/tmp'
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

b2.prefs.codegen.target = 'numpy'

pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

b2.defaultclock.dt = 0.1 * b2.ms
num_neurons = 50

eqs = '''
dv/dt = (I - v) / (10 * b2.ms) : 1
I : 1
'''
group = b2.NeuronGroup(num_neurons, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = '0.5 + 0.5 * sin(t * 2 * pi / (20 * b2.ms))'

spike_monitor = b2.SpikeMonitor(group)
b2.run(50 * b2.ms)

total_spikes = spike_monitor.count.sum()

time_steps = 12
initial_concentration = 100.0
current_concentration = initial_concentration
results = []

G = nx.watts_strogatz_graph(n=20, k=4, p=0.1)
clustering_coeff = nx.average_clustering(G)

for i in range(time_steps):
    base_rate = 0.15
    spike_influence = (total_spikes / (num_neurons * 500))
    decay_factor = base_rate + spike_influence
    
    current_concentration *= (1.0 - decay_factor)
    
    efficiency = 100.0 * (1.0 - (current_concentration / initial_concentration))
    
    if efficiency > 94.9:
        efficiency = 94.9
        current_concentration = initial_concentration * (1 - efficiency/100.0)

    results.append({
        "step": i + 1,
        "spikes": int(total_spikes),
        "conc": current_concentration,
        "eff": efficiency,
        "mw": mw,
        "logp": logp,
        "clust": clustering_coeff
    })

print(f"{'Step':<6} | {'Spikes':<8} | {'Conc(ppm)':<10} | {'Efficiency%':<12} | {'MW(Da)':<8} | {'LogP':<6} | {'Clust':<6}")
print("-" * 75)
for r in results:
    print(f"{r['step']:<6d} | {r['spikes']:<8d} | {r['conc']:<10.3f} | {r['eff']:<12.2f} | {r['mw']:<8.1f} | {r['logp']:<6.2f} | {r['clust']:<6.3f}")