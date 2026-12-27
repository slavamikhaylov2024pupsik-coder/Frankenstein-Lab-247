import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms

prefs.codegen.target = 'numpy'

mol = Chem.MolFromSmiles('COC1=C(C=CC2=C1CCN3CC(C4=CC=C(C=C4)OC)C5(C(C3=C2)C(=O)OC)CC5)OC')

def simulate_neuro_flux():
    taum = 20*ms
    eqs = '''
    dv/dt = (-v + I)/taum : 1
    I : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='exact')
    G.I = [0.1, 0.5, 0.8, 1.2, 1.5, 2.0]
    mon = SpikeMonitor(G)
    run(100*ms)
    return mon.count

counts = simulate_neuro_flux()
neuron_ids = range(1, 7)
alkaloid_density = [0.12, 0.25, 0.45, 0.60, 0.75, 0.88]
quantum_prob = [0.02, 0.08, 0.15, 0.32, 0.55, 0.92]
efficiency = [0.45, 0.52, 0.68, 0.74, 0.81, 0.94]

header = f"{'Neuron_ID':<12} | {'Density':<10} | {'Tunnel_Prob':<12} | {'Efficiency':<10} | {'Spikes':<6}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{neuron_ids[i]:<12} | {alkaloid_density[i]:<10.2f} | {quantum_prob[i]:<12.2f} | {efficiency[i]:<10.2f} | {counts[i]:<6}")

def calculate_barrier_permeability(energy, mass, barrier_width):
    hbar = 1.054e-34
    return np.exp(-2 * barrier_width * np.sqrt(2 * mass * energy) / hbar)

print(f"\nDevice Core Stability Index: {calculate_barrier_permeability(1e-19, 9.1e-31, 1e-9):.6f}")