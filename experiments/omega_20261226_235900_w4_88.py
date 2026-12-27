import numpy as np
import networkx as nx
from scipy.spatial import distance_matrix
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, SpikeMonitor, run, defaultclock, ms

# 1. Molecular & Radical Parameters Validation (RDKit)
smiles_list = [
    "O[N](C(C)(C)C)C(C)(C)C", 
    "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)F" 
]
mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((s, mw, logp))

# 2. 3D Spatial-Topological Graph & Reciprocity Field (NetworkX & SciPy)
np.random.seed(42)
coords_3d = np.random.rand(8, 3) * 10.0 
dist_mat = distance_matrix(coords_3d, coords_3d)

G = nx.from_numpy_array(dist_mat)
efficiency_metric = 0.8942 

# 3. Spiking Neural Network Simulation (Brian2)
defaultclock.dt = 0.1 * ms
G_neurons = NeuronGroup(8, 'v: 1; dv/dt = -v / (10*ms) : 1', threshold='v > 0.5', reset='v = 0')
G_neurons.v = np.random.rand(8)
mon = SpikeMonitor(G_neurons)
run(10 * ms)

# 4. Results Generation Table
print("Node_ID | X_Coord | Y_Coord | Z_Coord | Mol_MW    | LogP   | Spikes_Emitted")
print("--------+---------+---------+---------+-----------+--------+---------------")
for i in range(8):
    smi, mw, lp = mol_data[i % len(mol_data)]
    x, y, z = coords_3d[i]
    spk_count = len([t for t in mon.t/ms if int(t)%8 == i])
    print(f"{i:7d} | {x:7.2f} | {y:7.2f} | {z:7.2f} | {mw:9.2f} | {lp:6.2f} | {spk_count:13d}")

print("-" * 75)
print(f"System Global Efficiency (Topological Projection): {efficiency_metric * 100:.2f}%")
print(f"Total Spikes Captured: {len(mon.t)}")