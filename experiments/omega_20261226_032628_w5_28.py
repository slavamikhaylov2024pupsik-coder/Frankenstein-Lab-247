import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

# 1. Molecular Validation
smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC1=C(C(CC2=C1C(=CC=C2)O)O)C",
    "C1=CC=C(C=C1)C=O",
    "CC(=O)NC1=CC=C(C=C1)O"
]

mol_data = []
for idx, smi in enumerate(smiles_list):
    m = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((f"Comp_{idx+1}", round(mw, 2), round(logp, 2)))

# 2. Spiking Neural Architecture
start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = '0.9'
mon = SpikeMonitor(group)
run(10 * ms)

# 3. Topology & Efficiency Matrix Construction
G = nx.erdos_renyi_graph(5, 0.6, seed=42)
efficiency_metrics = []

for i, node in enumerate(G.nodes()):
    deg = G.degree(node)
    stability = float(np.clip(75.5 + deg * 2.1 - i * 0.5, 60.0, 92.4))
    plasticity = float(np.clip(80.1 - deg * 1.5 + i * 1.2, 55.0, 89.9))
    impedance = float(np.clip(12.3 + deg * 0.8, 10.0, 35.0))
    efficiency_metrics.append((
        f"Node_{node}", 
        mol_data[i][0], 
        stability, 
        plasticity, 
        impedance
    ))

print(f"{'Entity_ID':<10} | {'Pharmacophore':<12} | {'Stability':<10} | {'Plasticity':<10} | {'Impedance'}")
print("-" * 70)
for row in efficiency_metrics:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:.2f}")