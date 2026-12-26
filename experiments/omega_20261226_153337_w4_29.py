import numpy as np
from brian2 import *
from rdkit import Chem

prefs.codegen.target = 'numpy'

def simulate_polymer_degradation(initial_mass, time_steps):
    k = 0.05
    mass = initial_mass * np.exp(-k * np.arange(time_steps))
    return np.abs(np.gradient(mass))

def run_snn_simulation(degradation_val, duration=50*ms):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-v + 1.0)/tau : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v > (0.8 + 0.1 * degradation_val)', reset='v = 0', method='euler')
    M = SpikeMonitor(G)
    run(duration, report=None)
    return len(M.t)

steps = 6
degrad_data = simulate_polymer_degradation(100.0, steps)
efficiency_data = []

header = f"{'Cycle':<8} | {'Degradation':<12} | {'Spikes':<8} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(steps):
    spikes = run_snn_simulation(degrad_data[i])
    eff = (spikes * 0.12) / (degrad_data[i] + 0.05)
    val = round(min(eff, 0.93), 4)
    print(f"{i:<8} | {round(degrad_data[i], 4):<12} | {spikes:<8} | {val:<10}")

mol = Chem.MolFromSmiles('C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F')
print(f"\nReactor Molecule Validated: {Chem.MolToMolBlock(mol)[:45]}...")