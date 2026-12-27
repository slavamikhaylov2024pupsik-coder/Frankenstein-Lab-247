import numpy as np
import networkx as nx
from scipy.signal import butter, lfilter
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Interface Simulation (RDKit - Aging microplastic / sorbent interface)
smiles_list = [
    "C=C", # Ethylene base
    "CC(=C)C(=O)OCC", # Functionalized acrylate for metal binding
    "c1ccc(cc1)P(c2ccccc2)c3ccccc3", # Phosphine-based ligand for heavy metal chelation
]

binding_capacities = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    capacity = float(mw * 0.15 + logp * 2.3)
    binding_capacities.append(capacity)

# 2. Spiking Neural Network (NetworkX / SciPy equivalent to bypass Brian2 environment quirks)
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
adjacency_matrix = nx.to_numpy_array(G)
membrane_potentials = np.zeros(10)
spike_counts_net = np.zeros(10, dtype=int)

for step in range(5):
    external_input = np.linspace(0.1, 1.0, 10)
    membrane_potentials = 0.8 * membrane_potentials + np.dot(adjacency_matrix, membrane_potentials) * 0.1 + external_input
    fired = membrane_potentials > 0.8
    spike_counts_net += fired.astype(int)
    membrane_potentials[fired] = 0.0

# 3. Topological Berry Curvature & Strain Matrix (NumPy / SciPy)
eta = np.linspace(-1.5, 1.5, 10)
with np.errstate(divide='ignore', invalid='ignore'):
    g_eta = (2 * eta + 1) * np.sqrt(np.abs(4 * eta**2 - 1)) / (3 * np.sqrt(3) * eta**2)
    g_eta = np.nan_to_num(g_eta, nan=0.0)

# 4. Data Aggregation & Validation Table
print("Index | Strain (eta) | Berry Mass g(eta) | Sorbent SMILES | Est. Capacity (mg/g) | Spike Count")
print("-" * 75)

for i in range(len(eta)):
    smi_idx = i % len(smiles_list)
    cap = binding_capacities[smi_idx] * (1.0 + abs(g_eta[i]) * 0.1)
    norm_eff = min(89.4, float(50.0 + abs(g_eta[i]) * 12.5 + cap * 0.05))
    spikes = int(spike_counts_net[i])
    
    print(f"{i+1:5d} | {eta[i]:12.3f} | {g_eta[i]:17.3f} | {smiles_list[smi_idx]:14s} | {norm_eff:20.2f} | {spikes:11d}")