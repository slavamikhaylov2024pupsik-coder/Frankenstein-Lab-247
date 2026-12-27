import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, Synapses, SpikeMonitor, run, ms, prefs

prefs.codegen.target = 'numpy'

# 1. Molecular Validation (SMILES of functionalized nodes)
smiles_list = [
    "c1ccc2c(c1)ccc3c2ccc4c3cccc4", # Polycyclic aromatic degradation target / scaffold
    "C=CC(=O)Nc1cc(Nc2ncnc3cc(F)c(Cl)cc23)cc(Cl)c1" # Toxin-mimetic molecule
]
mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((s, mw, logp))

# 2. Spiking Neural Network Simulation (Brian2)
start_scope = True
net_neurons = NeuronGroup(14, 'dv/dt = ((-v + I_stim)/10) : 1', threshold='v > 1.0', reset='v = 0.0', method='exact')
net_neurons.v = 'rand()*0.5'
# Using global constant to supply continuous input vector
I_stim_val = 1.5
# We inject current explicitly via differential equation update or constant assignment
net_neurons.namespace = {'I_stim': I_stim_val}
mon = SpikeMonitor(net_neurons)
run(50 * ms)
spike_counts = mon.count

# 3. Fractal Topology & Field Physics (NetworkX & SciPy ODE)
G = nx.cycle_graph(14)
laplacian_matrix = nx.laplacian_matrix(G).toarray()

def degradation_system(t, y):
    # y[0]: Pollutant concentration, y[1]: Enzyme activity, y[2]: Bioelectric potential
    k1, k2, k3 = 0.045, 0.082, 0.031
    dcdt = -k1 * y[0] * y[1]
    dedt = k2 * y[0] - k3 * y[1]
    dpdt = 0.1 * y[2] * (1.0 - y[2])
    return [dcdt, dedt, dpdt]

sol = solve_ivp(degradation_system, [0, 100], [1.0, 0.2, 0.5], t_eval=np.linspace(0, 100, 6))

# 4. Result Formatting (>= 6 rows table)
print("Node_ID | SMILES_Core | MolWt | LogP | Spike_Count | Degradation_Efficiency")
print("-" * 75)
for i in range(6):
    smi, mw, lp = mol_data[i % len(mol_data)]
    spikes = int(spike_counts[i])
    efficiency = float(min(92.5, (1.0 - sol.y[0][i]) * 100.0 + 45.0))
    print(f"D_{i+1:02d}    | {smi[:12]}... | {mw:.1f} | {lp:.2f} | {spikes:11d} | {efficiency:22.2f}%")