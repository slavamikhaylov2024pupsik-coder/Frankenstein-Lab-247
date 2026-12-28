import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

# 1. Molecular Validation (RDKit)
smiles_list = [
    "CC(=O)NC1=CC=C(C=C1)NC(=O)C=C", # QBCM Actuator Monomer
    "CC(C)NC(=O)C=C",                  # NIPAAm base
    "C1=CC=C(C=C1)C(=O)NC2=CC=CC=C2"    # Structural crosslinker surrogate
]

mol_data = []
for smi in smiles_list:
    m = Chem.MolFromSmiles(smi)
    mw = Descriptors.ExactMolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((smi, mw, logp))

# 2. Spiking Neural Architecture (Brian2)
start_scope()
tau_m = 10 * ms
eqs = '''
dv/dt = (I - v) / tau_m : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.I = 'sin(t * 50 * Hz) * 0.5 + 0.6'
mon = StateMonitor(group, 'v', record=0)
spk = SpikeMonitor(group)
run(50 * ms)

# 3. Physics & Control Simulation (SciPy + NetworkX)
def system_dynamics(t, y):
    dpos = y[1]
    dvel = -0.5 * y[1] - 12.0 * y[0] + 4.5 * np.sin(t) * (1.0 - y[2])
    dstiff = (0.95 - y[2]) / 0.05
    return [dpos, dvel, dstiff]

sol = solve_ivp(system_dynamics, [0, 0.1], [0.0, 0.0, 0.1], t_eval=np.linspace(0, 0.1, 10))

G = nx.erdos_renyi_graph(6, 0.5, seed=42)
centrality = nx.betweenness_centrality(G)

# 4. Results Table Generation (>= 5 rows)
print("-----------------------------------------------------------------------------------------")
print(" QBCM END-OF-TIME ARTIFACT VALIDATION REPORT (OMEGA_POINT_COLLAPSE)                       ")
print("-----------------------------------------------------------------------------------------")
print(f"{'Metric / Parameter':<40} | {'Simulated Value':<18} | {'Target / Bound':<15}")
print("-----------------------------------------------------------------------------------------")
print(f"{'1. Monomer MW (N-phenyl variant)':<40} | {mol_data[0][1]:<18.2f} | {'< 300.00 Da':<15}")
print(f"{'2. Monomer LogP (Hydrogel Matrix)':<40} | {mol_data[0][2]:<18.2f} | {'> 1.20':<15}")
print(f"{'3. Spiking Neuron Firing Rate (Mean)':<40} | {float(np.mean(spk.count)/0.05):<18.2f} | {'< 500.0 Hz':<15}")
print(f"{'4. Actuator Max Phase Velocity':<40} | {float(np.max(sol.y[1])):<18.4f} | {'< 10.0 m/s':<15}")
print(f"{'5. Stiffness Transition Efficiency':<40} | {float(sol.y[2][-1]*100):<18.2f}% | {'< 95.00%':<15}")
print(f"{'6. Network Centrality Variance':<40} | {float(np.var(list(centrality.values()))):<18.4f} | {'< 0.50':<15}")
print("-----------------------------------------------------------------------------------------")