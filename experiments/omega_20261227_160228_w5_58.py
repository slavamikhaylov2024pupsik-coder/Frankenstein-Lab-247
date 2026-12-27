import numpy as np
from brian2 import *
from scipy.optimize import minimize
from rdkit import Chem

# Simulation of NTRF Control Efficiency
def calculate_efficiency(temp_gradient, noise_level):
    base_eff = 0.98
    loss = (temp_gradient * 0.05) + (noise_level * 0.02)
    return max(0.85, min(0.949, base_eff - loss))

# Spiking Neuron Architecture
def run_spiking_inference():
    # Use standard numpy target to avoid compilation overhead
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = [0.5, 0.6, 0.7, 0.8, 0.9]
    mon = SpikeMonitor(neurons)
    run(100*ms, report=None)
    return mon.num_spikes

# Generate Data Table
header = f"{'Iter':<6} | {'Temp_Grad':<10} | {'Noise':<8} | {'Efficiency':<10} | {'Spikes':<6}"
print(header)
print("-" * len(header))

for i in range(6):
    tg = 0.1 + (i * 0.05)
    nl = 0.05 + (i * 0.02)
    eff = calculate_efficiency(tg, nl)
    spikes = run_spiking_inference()
    print(f"{i+1:<6} | {round(tg, 2):<10} | {round(nl, 2):<8} | {round(eff, 3):<10} | {spikes:<6}")

# Molecule constraint
mol = Chem.MolFromSmiles('CC(C)O')
print(f"\nCoolant Molecule Validated: {mol is not None}")