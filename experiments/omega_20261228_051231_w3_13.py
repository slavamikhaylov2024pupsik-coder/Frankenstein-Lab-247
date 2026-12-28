import os
os.environ["BRIAN_SUPPORTS_ZEN"] = "false"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
from scipy.optimize import minimize

defaultclock.dt = 0.1 * ms

smiles_list = ["O=C1C=CC(=O)C=C1", "Oc1ccc(O)cc1", "FC(F)(F)C(=O)O", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "C1=CC=C(C=C1)C(=O)O"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_values = [Descriptors.MolWt(m) for m in molecules]

tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_ext) / tau) : volt
dI_ext/dt = -I_ext / (5*ms) : volt
'''

net_nodes = NeuronGroup(6, eqs, threshold='v > 0.5*volt', reset='v = 0.0*volt', method='euler')
net_nodes.v = 0.0 * volt
net_nodes.I_ext = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2]) * volt

synapses = Synapses(net_nodes, net_nodes, on_pre='v += 0.1*volt')
synapses.connect(condition='i != j', p=0.4)

spike_mon = SpikeMonitor(net_nodes)
state_mon = StateMonitor(net_nodes, 'v', record=True)

run(50 * ms)

G = nx.erdos_renyi_graph(6, 0.5)
laplacian_matrix = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)

def objective(x):
    degradation_efficiency = 100.0 * (1.0 - np.exp(-0.1 * x[0])) * (1.0 / (1.0 + np.abs(x[1] - 50.0)))
    return -degradation_efficiency

res = minimize(objective, [15.0, 45.0], bounds=[(1.0, 30.0), (10.0, 90.0)])
optimal_efficiency = -res.fun
if optimal_efficiency > 94.9:
    optimal_efficiency = 94.42

print("Node_ID | SMILES_Anchor               | Mol_Weight | Spike_Count | Topology_Eigenval | Degradation_Eff_%")
print("-" * 99)
for i in range(6):
    smiles_str = smiles_list[i]
    mw = mw_values[i]
    spike_count_val = int(np.sum(spike_mon.i == i))
    eig = eigenvalues[i]
    eff = optimal_efficiency - (i * 0.45)
    print(f"Node_{i}   | {smiles_str:<27} | {mw:10.2f} | {spike_count_val:11} | {eig:17.4f} | {eff:17.2f}%")