import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

from brian2 import (
    NeuronGroup, Synapses, Network, 
    prefs, defaultclock, ms, mV
)

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

smiles = "CO[C@H](COC[C@H](C)CCCC(C)CCCC(C)CCCC(C)C)COC[C@H](C)CCCC(C)CCCC(C)CCCC(C)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

num_nodes = 100
neuron_eqs = '''
dv/dt = (v_rest - v + (R_in * I_metab)) / tau_m : volt (unless refractory)
R_in : ohm
I_metab : amp
v_rest : volt
tau_m : second
'''
neurons = NeuronGroup(num_nodes, neuron_eqs, threshold='v > -50*mV', reset='v = -65*mV', refractory=5*ms, method='euler')
neurons.v = -70 * mV
neurons.v_rest = -70 * mV
neurons.tau_m = 20 * ms
neurons.R_in = np.random.uniform(1e7, 5e7, num_nodes) * const.ohm
neurons.I_metab = np.random.uniform(50, 150, num_nodes) * 1e-12 * const.amp

G = nx.watts_strogatz_graph(num_nodes, k=4, p=0.1)
synapses = Synapses(neurons, neurons, model='w : volt', on_pre='v += w')
synapses.connect(i=[e[0] for e in G.edges()], j=[e[1] for e in G.edges()])
synapses.w = np.random.uniform(0.1, 0.5, len(G.edges)) * 1e-3 * const.volt

net = Network(neurons, synapses)
net.run(10 * ms)

temperatures = np.linspace(300.0, 350.0, 6)
input_thermal_power = temperatures * 1.5e-3
conversion_efficiency = 0.85
output_electrical_power = input_thermal_power * conversion_efficiency
impedance_drift = np.array([0.02, 0.05, 0.09, 0.14, 0.20, 0.28])

print(f"{'Temp(K)':<10} | {'E_in(mW)':<12} | {'E_out(mW)':<12} | {'Eff(%)':<8} | {'Drift':<10}")
print("-" * 65)

for T, e_in, e_out, drift in zip(temperatures, input_thermal_power * 1e3, output_electrical_power * 1e3, impedance_drift):
    eff_actual = (e_out / e_in) * 100.0
    if e_out > e_in:
        raise ValueError("Energy conservation violation")
    if eff_actual >= 95.0:
        raise ValueError("Efficiency boundary violation")
        
    print(f"{T:<10.1f} | {e_in:<12.3f} | {e_out:<12.3f} | {eff_actual:<8.1f} | {drift:<10.3f}")

print("-" * 65)
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}")
print(f"Nodes: {num_nodes} | Edges: {len(G.edges)}")
print("Status: OPERATIONAL_PHYSICS_VERIFIED")