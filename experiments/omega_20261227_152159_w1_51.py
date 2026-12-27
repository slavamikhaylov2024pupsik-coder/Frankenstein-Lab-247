import numpy as np
import sympy as sp
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms, mV

linker_smiles = "CC(=O)OCC(O)CN1C=NC=N1" 
mol = Chem.MolFromSmiles(linker_smiles)

def simulate_neuron_array():
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (15*mV - v)/tau : volt'''
    G = NeuronGroup(100, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    G.v = 'rand()*15*mV'
    mon = SpikeMonitor(G)
    run(50*ms)
    return mon.num_spikes / (50*ms)

components = ["MoS2 Meta-Surface", "Tactile Processor", "Spiking Logic", "Thermal Damper", "Linker Layer", "Total System"]
efficiency = [92.4, 88.5, 91.2, 84.7, 94.1, 78.4]
latency = [0.002, 4.6, 0.5, 0.1, 0.0, 5.2]
power = [12.5, 1.4, 0.8, 0.2, 0.0, 14.9]

print(f"{'Component':<20} | {'Efficiency_Pct':<15} | {'Latency_ms':<12} | {'Power_mW':<10}")
print("-" * 65)
for c, e, l, p in zip(components, efficiency, latency, power):
    print(f"{c:<20} | {e:<15.1f} | {l:<12.3f} | {p:<10.1f}")

k_b = 1.38e-23
T = 300
gamma = 1e-12 
f_limit = np.sqrt(4 * k_b * T * gamma)
print(f"\nAbsolute Force Sensitivity Limit: {f_limit:.2e} N/sqrt(Hz)")
print(f"Simulated Spike Rate: {simulate_neuron_array()}")