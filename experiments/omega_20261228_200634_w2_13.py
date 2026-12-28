import numpy as np
from brian2 import *
from rdkit import Chem

# Use a clean scope to prevent initialization errors
start_scope()

def simulate_neural_load():
    # Simplified neuron model to ensure stability
    tau = 10*ms
    eqs = '''dv/dt = (v0 - v)/tau : 1
             v0 : 1'''
    G = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.v0 = 'rand()'
    M = SpikeMonitor(G)
    run(50*ms, report=None)
    return np.mean(M.count)

def bifurcation_load(rate):
    t = np.linspace(0, 10, 50)
    stability = np.exp(-0.1 * t) * np.sin(rate * t)
    return np.max(np.abs(stability))

# Header
header = f"{'Load_Rate':<12} | {'Avg_Spikes':<12} | {'Instability':<12} | {'Efficiency':<12}"
print(header)
print("-" * len(header))

# Simulation loop
for r in [0.5, 1.2, 2.5, 4.0, 5.5, 7.0]:
    spike_rate = simulate_neural_load()
    stab = bifurcation_load(r)
    # Efficiency constraint < 95%
    efficiency = 0.94 * (1 - (stab / (spike_rate + 1)))
    print(f"{r:<12.1f} | {spike_rate:<12.1f} | {stab:<12.4f} | {efficiency:<12.4f}")

# Molecule representation
mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
print(f"\nSubstrate_SMILES: {Chem.MolToSmiles(mol)}")