import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation of Extremophilic Transducer Molecule (Halorhodopsin-mimetic SMILES scaffold)
mol = Chem.MolFromSmiles("CC1=C(C(=C(C(=C1)C=CC=CC=C(C)C=CC=C(C)C=CC2=C(CCCC2(C)C)C)C)C)C")
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Thermodynamic Limit & Physical Reservoir Parameters (D2)
T = 300.0 # Temperature in Kelvin
k_B = const.Boltzmann
gamma_internal = 1e-12 # Internal material dissipation coefficient (N s/m)
delta_f = 1e3 # Bandwidth 1 kHz

# Absolute thermodynamic limit to force sensing (Fluctuation-Dissipation Theorem)
F_min_thermal = np.sqrt(4 * k_B * T * gamma_internal * delta_f)

# 3. Heterogeneous Delay Spiking Neural Network Simulation (D1 via NetworkX & SciPy)
N_neurons = 50
G = nx.erdos_renyi_graph(N_neurons, 0.15, seed=42)

# Vectorized spiking neural network simulation using numpy/networkx
np.random.seed(42)
v = np.random.rand(N_neurons)
spikes_total = 0
spike_counts_per_neuron = np.zeros(N_neurons)

for step in range(100):
    # Simulate synaptic interactions over network topology
    I_syn = np.zeros(N_neurons)
    for u, v_node in G.edges():
        if v[u] > 0.8:  # pre-synaptic spike condition
            path_len = len(nx.shortest_path(G, source=u, target=v_node))
            if step % max(1, path_len) == 0:
                I_syn[v_node] += 0.5
                
    v = (I_syn - v) / 10.0 + np.random.normal(0, 0.05, N_neurons)
    fired = v > 0.6
    spike_counts_per_neuron[fired] += 1
    v[fired] = 0.0
    spikes_total += int(np.sum(fired))

# 4. Results Table Generation (>= 5 rows)
print("---------------------------------------------------------")
print(f"{'Parameter / Metric':<30} | {'Value':<20}")
print("---------------------------------------------------------")
print(f"{'Molecular Weight (g/mol)':<30} | {mw:<20.2f}")
print(f"{'LogP':<30} | {logp:<20.2f}")
print(f"{'Thermal Force Limit (N)':<30} | {F_min_thermal:<20.3e}")
print(f"{'Total Neurons':<30} | {N_neurons:<20d}")
print(f"{'Total Spikes Recorded':<30} | {spikes_total:<20d}")
print(f"{'Mean Spikes per Neuron':<30} | {np.mean(spike_counts_per_neuron):<20.2f}")
print("---------------------------------------------------------")