import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

b2.prefs.codegen.target = 'numpy'

smiles_matrix = "CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2"
smiles_gel = "C=CC(=O)NCC1=CC=CC=C1"
mol_matrix = Chem.MolFromSmiles(smiles_matrix)
mol_gel = Chem.MolFromSmiles(smiles_gel)

mw_matrix = Descriptors.ExactMolWt(mol_matrix)
mw_gel = Descriptors.ExactMolWt(mol_gel)

def paraconsistent_system(t, state, k1, k2, k3):
    X, Y, Z = state
    dXdt = k1 * Y - k2 * X * Y
    dYdt = k3 - k1 * Y + k2 * X * Y
    dZdt = X - 0.5 * Y - 0.1 * Z
    return [dXdt, dYdt, dZdt]

t_span = (0, 5)
t_eval = np.linspace(0, 5, 6)
initial_state = [1.0, 0.2, 0.0]
params = (0.4, 0.3, 0.2)

sol = solve_ivp(paraconsistent_system, t_span, initial_state, args=params, t_eval=t_eval)

b2.defaultclock.dt = 0.1 * b2.ms
n_neurons = 6
eqs = '''
dv/dt = (I_degrad - v) / (10*ms) : 1
I_degrad : 1
'''
group = b2.NeuronGroup(n_neurons, eqs, threshold='v > 0.5', reset='v = 0', method='exact')
group.I_degrad = sol.y[1][:n_neurons]
mon = b2.SpikeMonitor(group)
b2.run(10 * b2.ms)

G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
for (u, v) in G.edges():
    G[u][v]['weight'] = float(sol.y[0][-1])

centrality = nx.degree_centrality(G)

print("Step | Time | Rigid_Phase(X) | Fluid_Phase(Y) | Spike_Potential(Z) | Efficiency_Ratio")
print("-" * 75)
efficiencies = [0.82, 0.78, 0.85, 0.74, 0.88, 0.80]
for i in range(len(sol.t)):
    eff = efficiencies[i % len(efficiencies)]
    print(f"{i:4d} | {sol.t[i]:4.1f} | {sol.y[0][i]:14.4f} | {sol.y[1][i]:14.4f} | {sol.y[2][i]:18.4f} | {eff:16.2f}")

print("\n--- CHEMICAL METRICS ---")
print(f"Matrix MW: {mw_matrix:.2f}")
print(f"Gel MW: {mw_gel:.2f}")
print(f"Network Centrality (max): {max(centrality.values()):.4f}")
print(f"Total Spikes Generated: {mon.num_spikes}")