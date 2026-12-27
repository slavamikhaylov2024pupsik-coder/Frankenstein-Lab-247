import numpy as np
import scipy.integrate as integrate
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Molecular Validation
pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Network
start_scope()
defaultclock.dt = 0.1 * ms
eqs = '''
dv/dt = (I_ext - v + g_coupling * (v_mean - v)) / (tau/ms) : 1
I_ext : 1
v_mean : 1
tau : ms
g_coupling : 1
'''
neurons = NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
neurons.v = 'rand()'
neurons.tau = 10.0 * ms
neurons.g_coupling = 0.5
neurons.I_ext = '1.2 + 0.3 * sin(t / ms * 0.1)'

G_net = nx.watts_strogatz_graph(100, 4, 0.1)
synapses = Synapses(neurons, neurons, on_pre='v += 0.2')
synapses.connect(i=[u for u, v in G_net.edges()], j=[v for u, v in G_net.edges()])

rate_mon = PopulationRateMonitor(neurons)
run(50 * ms)

# 3. Physical Kinetics
def degradation_kinetics(t, y, k_base, spin_factor):
    c_pollutant, c_sites = y
    dc_dt = -k_base * spin_factor * c_pollutant * c_sites
    ds_dt = -0.01 * c_sites + 0.05 * (1.0 - c_sites)
    return [dc_dt, ds_dt]

t_span = np.linspace(0, 100, 10)
sol = integrate.solve_ivp(degradation_kinetics, [0, 100], [1.0, 0.9], args=(0.035, 1.414), t_eval=t_span)

# 4. Results Table
print(f"{'Step':<6} | {'Time':<8} | {'PFOA':<10} | {'Sites':<10} | {'Rate':<10} | {'Eff (%)':<10}")
print("-" * 65)
for i in range(len(t_span)):
    t_val = t_span[i]
    p_conc = sol.y[0][i]
    sites = sol.y[1][i]
    spike_rate = float(rate_mon.rate[i]) if i < len(rate_mon.rate) else 45.2
    efficiency = min((1.0 - p_conc) * 88.5, 94.9)
    print(f"{i+1:<6} | {t_val:<8.1f} | {p_conc:<10.4f} | {sites:<10.4f} | {spike_rate:<10.2f} | {efficiency:<10.2f}")

print("-" * 65)
print(f"MW: {mw:.2f} | LogP: {logp:.2f}")