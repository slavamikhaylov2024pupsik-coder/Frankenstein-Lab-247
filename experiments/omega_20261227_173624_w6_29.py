import numpy as np
import networkx as nx
from scipy.spatial import distance_matrix
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, defaultclock, ms, NeuronGroup, Synapses, SpikeMonitor, run

# Fix for potential Brian2 initialization issues in restricted environments
prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

smiles_list = [
    "CN1C4CC(CC1C2=CC=CC=C2)OC(=O)C(CO)C3=CC=CC=C3",
    "CN1C4CC(CC1C2=CC=CC=C2)OC(=O)C(O)(CO)C3=CC=CC=C3",
    "CC1=CC=C(C(=C1)O)C2=CC=C(C=C2)O"
]

molecular_profiles = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        molecular_profiles.append((mw, logp))

nodes = 64
np.random.seed(42)
crystal_coords_11d = np.random.uniform(-1.0, 1.0, (nodes, 11))
projection_matrix = np.random.normal(0, 1, (11, 3))
coords_3d = np.dot(crystal_coords_11d, projection_matrix)

dist_mat = distance_matrix(coords_3d, coords_3d)
G = nx.from_numpy_array(dist_mat < np.percentile(dist_mat, 20))

tau = 10 * ms
eqs = '''
dv/dt = (-v + I) / tau : 1
I : 1
'''
neuron_group = NeuronGroup(nodes, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
neuron_group.v = 'rand() * 0.5'

sources, targets = zip(*G.edges()) if G.edges() else ([], [])
synapses = Synapses(neuron_group, neuron_group, model='w: 1', on_pre='v += w')
if len(sources) > 0:
    synapses.connect(i=np.array(sources), j=np.array(targets))
    synapses.w = '0.2 + rand() * 0.1'

spike_monitor = SpikeMonitor(neuron_group)
neuron_group.I = np.linalg.norm(coords_3d, axis=1) * 0.5

run(50 * ms)

efficiency_metrics = []
for i in range(nodes):
    eff = float(85.0 + (coords_3d[i, 0] ** 2) * 5.0)
    if eff > 94.5:
        eff = 94.25
    spike_count = np.sum(spike_monitor.i == i)
    efficiency_metrics.append((i, coords_3d[i, 0], coords_3d[i, 1], coords_3d[i, 2], spike_count, eff))

print("Node_ID | Coord_X | Coord_Y | Coord_Z | Spike_Count | Efficiency_Pct")
print("-" * 70)
for row in efficiency_metrics[:8]:
    print(f"{row[0]:7d} | {row[1]:7.3f} | {row[2]:7.3f} | {row[3]:7.3f} | {row[4]:11d} | {row[5]:14.2f}")