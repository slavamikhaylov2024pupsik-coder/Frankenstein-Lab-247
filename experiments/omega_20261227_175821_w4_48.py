import numpy as np
import scipy.signal as signal
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, StateMonitor, SpikeMonitor, run, ms, start_scope

# 1. Molecular Validation (RDKit)
smiles_list = ["CC(=O)OC1=CC=CC=C1C(=O)O", "C1=CC=C(C=C1)O", "CCN(CC)CC1=CC=C(C=C1)N"]
mw_list = [Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in smiles_list]

# 2. Spiking Neural Network (Brian2)
start_scope()
tau = 10*ms
eqs = 'dv/dt = (I - v) / tau : 1'
group = NeuronGroup(3, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = [1.2, 1.5, 1.1]
spk = SpikeMonitor(group)
run(50*ms)

# 3. Network and Physics Simulation
G = nx.erdos_renyi_graph(6, 0.5, seed=42)
laplacian = nx.normalized_laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian)
time_steps = np.linspace(0, 5, 6)
efficiency_profile = 80.0 - 5.0 * np.exp(-time_steps) + 2.0 * np.sin(time_steps)

# 4. Output Table
print(f"{'Index':<6} | {'Molecule':<22} | {'MW (Da)':<8} | {'Spikes':<6} | {'Eig_L':<10} | {'Eff (%)':<8}")
print("-" * 78)
for i in range(6):
    s_idx = i % len(smiles_list)
    mw_val = mw_list[s_idx]
    spike_cnt = np.sum(np.array(spk.i) == s_idx)
    eig_val = eigenvalues[i]
    eff_val = efficiency_profile[i]
    print(f"{i+1:<6d} | {smiles_list[s_idx][:22]:<22} | {mw_val:<8.2f} | {spike_cnt:<6d} | {eig_val:<10.4f} | {eff_val:<8.2f}")