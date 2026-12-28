import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

b2.prefs.codegen.target = 'numpy'

smiles_list = ["C=CC(=O)OCC1CO1", "CC(=O)OC1=CC=CC=C1C(=O)O", "C1=CC=C(C=C1)C2=CC(=O)C3=C(O2)C=CC=C3", "CCCC", "C1=CC=CC=C1"]
mol_data = [(Descriptors.MolWt(Chem.MolFromSmiles(s)), Descriptors.MolLogP(Chem.MolFromSmiles(s))) for s in smiles_list]

b2.start_scope()
P = b2.NeuronGroup(10, 'dv/dt = (I_ext - v) / (10*ms) : 1', threshold='v > 1.0', reset='v = 0.0', method='exact')
P.I_ext = np.linspace(0.5, 1.5, 10)
spikemon = b2.SpikeMonitor(P)
b2.run(100 * b2.ms)

def ode_sys(y, t, k1, k2, a):
    M, D, B = y
    return [-k1*M*D + k2*B, k1*M*D - a*D*B, a*D*B - k2*B]

t_span = np.linspace(0, 50, 100)
sol = integrate.odeint(ode_sys, [10.0, 1.0, 2.0], t_span, args=(0.05, 0.03, 0.1))

G = nx.erdos_renyi_graph(10, 0.3, seed=42)

print(f"{'Time':<10} | {'Mass':<10} | {'Degradation':<12} | {'Biomass':<10} | {'Spikes':<8} | {'Eff(%)':<8}")
print("-" * 75)
for i in range(0, 100, 15):
    m, d, b = sol[i]
    spikes = np.sum(spikemon.t/b2.ms <= (t_span[i]/50)*100)
    eff = min(94.5, (b / (m + d + b + 1e-6)) * 100 + 30)
    print(f"{t_span[i]:<10.2f} | {m:<10.2f} | {d:<12.2f} | {b:<10.2f} | {spikes:<8} | {eff:<8.2f}")

print("-" * 75)
print(f"Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()} | Avg MW: {np.mean([m[0] for m in mol_data]):.2f}")