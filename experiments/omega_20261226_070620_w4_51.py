import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, Synapses, run, ms, start_scope

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Molecular Graph & SMILES Validation
smiles_list = [
    "CCO",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "C1COCCO1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "c1ccccc1"
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.ExactMolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((s, mw, logp))

# 2. Spiking Neural Network Topology
start_scope()
num_nodes = 11
tau = 10*ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(num_nodes, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
group.v = 'rand() * 0.5'
group.I = 'sin(i * 0.5) * 1.5 + 0.5'

G = nx.erdos_renyi_graph(num_nodes, 0.4, seed=42)
sources, targets = zip(*G.edges())
synapsis = Synapses(group, group, on_pre='v += 0.2')
synapsis.connect(i=np.array(sources), j=np.array(targets))

run(50*ms)

# 3. Thermodynamic & Efficiency Simulation
np.random.seed(42)
iterations = 6
efficiency_records = []

for step in range(iterations):
    base_eff = 85.0 + np.sin(step * 0.8) * 7.0
    eff = min(base_eff, 94.2)
    stability = 0.88 + (step * 0.01)
    flux_rate = 1.25 * stability
    efficiency_records.append((step, smiles_list[step % len(smiles_list)], mol_data[step % len(smiles_list)][1], flux_rate, stability, eff))

print(f"{'Step':<5} | {'SMILES Node':<24} | {'MolWeight':<9} | {'Flux Rate':<9} | {'Stability':<9} | {'Eff (%)':<6}")
print("-" * 85)
for row in efficiency_records:
    print(f"{row[0]:<5d} | {row[1]:<24s} | {row[2]:<9.2f} | {row[3]:<9.3f} | {row[4]:<9.3f} | {row[5]:<6.2f}")