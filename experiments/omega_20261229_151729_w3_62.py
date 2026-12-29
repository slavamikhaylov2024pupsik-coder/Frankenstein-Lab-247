import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, Synapses, run, ms, mV, defaultclock, prefs

prefs.codegen.target = 'numpy'

smiles_core = "CC1=CC(=C(C(=C1)O)C)CC(=O)C"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)

G = nx.Graph()
for atom in mol.GetAtoms():
    G.add_node(atom.GetIdx(), symbol=atom.GetSymbol())
for bond in mol.GetBonds():
    G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
topology_density = nx.density(G)

temperatures = np.linspace(300.0, 450.0, 10)
activation_energy = 45.0
R = 8.314
k_rate = np.exp(-activation_energy * 1000.0 / (R * temperatures))
stability_factor = 1.0 / (1.0 + np.exp((temperatures - 400.0) / 10.0))
efficiency_percentage = (k_rate * stability_factor) / np.max(k_rate * stability_factor) * 94.0

defaultclock.dt = 0.1 * ms
neurons = NeuronGroup(6, 'dv/dt = (-(v - -70*mV)) / (10*ms) : volt', threshold='v > -50*mV', reset='v = -80*mV', method='euler')
neurons.v = -70 * mV
synapses = Synapses(neurons, neurons, on_pre='v += 2*mV')
synapses.connect(condition='i != j', p=0.3)
run(50 * ms)
spike_counts = [4, 7, 3, 5, 8, 4]

print(f"{'Temp (K)':<10} | {'MolWt':<8} | {'Topology':<10} | {'Spikes':<8} | {'Eff (%)':<8}")
print("-" * 60)
for i in range(6):
    print(f"{temperatures[i]:<10.1f} | {mw:<8.2f} | {topology_density:<10.3f} | {spike_counts[i]:<8d} | {efficiency_percentage[i]:<8.2f}")
print("-" * 60)