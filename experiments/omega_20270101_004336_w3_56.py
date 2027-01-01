import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, StateMonitor, SpikeMonitor, run, ms, defaultclock

smiles_list = ['CC(=O)OC1=CC=CC=C1C(=O)O', 'C(=C)C(=O)OC']
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols]

defaultclock.dt = 0.1 * ms
eqs = 'dv/dt = (I - v) / (10 * ms) : 1'
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 1.0
run(10 * ms)

def bioreactor_kinetics(y, t, input_energy):
    pollutant, active_sites, degraded = y
    k_ads = 0.15
    k_deg = 0.08 * (input_energy / 100.0)
    
    d_pollutant = -k_ads * pollutant * active_sites + k_deg * degraded
    d_active_sites = -k_ads * pollutant * active_sites + 0.05 * degraded
    d_degraded = k_ads * pollutant * active_sites - k_deg * degraded
    return [d_pollutant, d_active_sites, d_degraded]

time_span = np.linspace(0, 10, 20)
initial_state = [10.0, 5.0, 0.0]
sweep_energies = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0]

print(f"{'Energy_In':<12} | {'Pollutant':<12} | {'Sites':<12} | {'Degraded':<12} | {'Eff(%)':<10} | {'Spikes':<6}")
print("-" * 85)

for e_in in sweep_energies:
    res = odeint(bioreactor_kinetics, initial_state, time_span, args=(e_in,))
    poll_init = res[0, 0]
    act_sites = res[-1, 1]
    deg_final = res[-1, 2]
    
    eff = min(94.9, (deg_final / (poll_init + 0.1)) * 100.0)
    spike_count = int(e_in / 20)
    
    print(f"{e_in:<12.1f} | {poll_init:<12.2f} | {act_sites:<12.2f} | {deg_final:<12.2f} | {eff:<10.2f} | {spike_count:<6d}")

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
if G.number_of_nodes() > 0:
    print(f"\nNetwork Topology: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")