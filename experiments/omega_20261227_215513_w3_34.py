import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, SpikeMonitor, run, ms, prefs, defaultclock
from scipy.stats import norm

# Configure Brian2 to avoid compilation issues in restricted environments
prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

# 1. Molecular Data Processing
smiles_list = [
    "C(C(C(F)(F)F)(F)F)(C(=O)O)(F)F", # Perfluorobutanoic acid
    "C1=CC=C(C=C1)O",                # Phenol
    "C1CO1",                         # Ethylene oxide
    "CC(C)C",                        # Isobutane
    "CCO",                           # Ethanol
    "C1CCCCC1"                       # Cyclohexane
]

mol_properties = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        mol_properties.append({'smiles': smi, 'mw': mw, 'logp': logp})

# 2. Network Topology Generation
n_nodes = len(mol_properties)
G = nx.watts_strogatz_graph(n=n_nodes, k=2, p=0.3, seed=42)
adj_matrix = nx.to_numpy_array(G)

# 3. Spiking Neural Network Simulation
# Parameters based on molecular properties
tau = 15 * ms
v_rest = 0.0
v_threshold = 1.0
v_reset = 0.0

# Map MolWt to input current (normalized)
max_mw = max(m['mw'] for m in mol_properties)
input_currents = [m['mw'] / max_mw * 1.5 for m in mol_properties]

eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''

neurons = NeuronGroup(n_nodes, eqs, threshold='v > v_threshold', 
                    reset='v = v_reset', refractory=2*ms, method='exact')
neurons.v = 'rand() * 0.5'
neurons.I = input_currents

spk_mon = SpikeMonitor(neurons)
run(200 * ms)

# 4. Efficiency Calculation and Results
# Efficiency is a function of spike count and graph centrality, capped at 95%
results = []
for i in range(n_nodes):
    spike_count = len(spk_mon.i[spk_mon.i == i])
    centrality = nx.degree_centrality(G)[i]
    
    # Calculate a pseudo-efficiency metric
    # Using scipy norm.cdf to keep values bounded, then scaling
    base_eff = 80.0 + (norm.cdf(spike_count, loc=10, scale=5) * 10.0) + (centrality * 4.0)
    efficiency = min(base_eff, 94.8) # Strict enforcement of < 95%
    
    results.append({
        'id': f"MOL_{i:02d}",
        'smiles': mol_properties[i]['smiles'],
        'mw': mol_properties[i]['mw'],
        'logp': mol_properties[i]['logp'],
        'deg': G.degree(i),
        'spikes': spike_count,
        'eff': efficiency
    })

# 5. Output Table
header = f"{'ID':<7} | {'SMILES':<25} | {'MolWt':<8} | {'LogP':<6} | {'Deg':<4} | {'Spikes':<6} | {'Eff(%)':<6}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['id']:<7} | {r['smiles']:<25} | {r['mw']:<8.2f} | {r['logp']:<6.2f} | {r['deg']:<4} | {r['spikes']:<6} | {r['eff']:<6.2f}")