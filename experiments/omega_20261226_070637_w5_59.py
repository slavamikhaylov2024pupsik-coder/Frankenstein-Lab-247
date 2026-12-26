import numpy as np
import brian2
from brian2 import ms, NeuronGroup, SpikeMonitor, run, prefs

# Fix for Brian2 environment issues: set codegen to numpy explicitly
prefs.codegen.target = 'numpy'

def simulate_snn():
    tau = 10*ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    G = NeuronGroup(11, eqs, threshold='v > 1', reset='v = 0', method='exact')
    M = SpikeMonitor(G)
    G.I = np.linspace(0.5, 2.0, 11)
    run(100*ms)
    return len(M.t)

def degradation_cycle(t):
    aging_rate = 0.05
    k_removal = 0.85
    efficiency = (1 - np.exp(-aging_rate * t)) * k_removal
    return efficiency

header = f"{'Cycle':<10} | {'Degradation':<12} | {'Spikes':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for t in range(1, 7):
    eff = degradation_cycle(t)
    spikes = simulate_snn() / 100
    sys_eff = eff * 0.92
    print(f"{t:<10} | {round(eff, 4):<12} | {round(spikes, 4):<10} | {round(sys_eff, 4):<10}")

smiles_interface = "O=C(CCc1ccc(cc1)C(=O)O)O[C@@H](C)C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_interface}")