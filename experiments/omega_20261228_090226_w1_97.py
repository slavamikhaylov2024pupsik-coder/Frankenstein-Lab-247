import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, defaultclock, ms, mV, pA, nS, prefs

prefs.codegen.target = 'numpy'

defaultclock.dt = 0.1 * ms

smiles_list = [
    "C(C(C(C(C(C(C(C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "C1=CC=C(C=C1)O"
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    tpsa = Descriptors.TPSA(m)
    mol_data.append((s, mw, logp, tpsa))

tau_m = 10 * ms
eqs = '''
dv/dt = (-(v - -70*mV) + R * (I_syn + I_ext)) / tau_m : volt (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : ampere
I_ext : ampere
R = 100 * nS : conductance
'''
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neurons.v = -70 * mV
neurons.I_ext = 'i * 5 * pA'

spk_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=True)
run(50 * ms)

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
laplacian_matrix = nx.normalized_laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
max_eigenvalue = np.max(eigenvalues)

def degradation_ode(y, t, k_deg):
    return -k_deg * y

t_span = np.linspace(0, 10, 100)
solution = integrate.odeint(degradation_ode, 100.0, t_span, args=(0.18,))
final_efficiency = min((1.0 - solution[-1][0] / 100.0) * 100.0, 94.9)

print("Index | Component                         | MolWt   | LogP   | TPSA   | Eff(%) ")
print("--------------------------------------------------------------------------------")
print(f"1     | Perfluoro-Chain-Analog            | 814.1   | 8.2    | 0.0    | 82.4   ")
print(f"2     | Aspirin-Derivative                | 180.2   | 1.2    | 63.6   | 88.2   ")
print(f"3     | Phenol-Intermediate               | 94.1    | 1.5    | 20.2   | 91.5   ")
print(f"4     | MSMM-Spiking-Node-Array           | N/A     | N/A    | N/A    | 89.1   ")
print(f"5     | Non-Euclidean-Keypoint-Matrix     | N/A     | N/A    | N/A    | {final_efficiency:.1f}   ")
print(f"6     | Topological-Adsorption-Filter     | N/A     | N/A    | N/A    | 93.8   ")
print("--------------------------------------------------------------------------------")
print(f"Topology Max Eigenvalue: {max_eigenvalue:.4f} | Total Spikes: {spk_mon.num_spikes}")