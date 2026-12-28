import numpy as np
from rdkit import Chem
from brian2 import *

# Set preference to avoid compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Chemical analysis using RDKit
mol = Chem.MolFromSmiles('CC1=CC(=O)OC1=CC=CC2=CC=CC=C2')
mol_weight = Chem.rdMolDescriptors.CalcExactMolWt(mol) if mol else 0

# Efficiency model (constrained to < 95%)
def calculate_efficiency(temp_gradient, bio_inhibition):
    base_eff = 0.88
    # Loss factors ensure efficiency stays below 95%
    loss = (0.00012 * temp_gradient) + (0.025 * bio_inhibition)
    return (base_eff - loss) * 100

# Brian2 Simulation Setup
start_scope()
tau = 15 * ms
v_rest = 0
v_threshold = 1
v_reset = 0

# Simple Leaky Integrate-and-Fire model
eqs = 'dv/dt = (1.1 - v) / tau : 1'
G = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
G.v = 'rand()'

# Monitor spikes
mon = SpikeMonitor(G)
run(120 * ms)

# Data generation for the output table
iterations = list(range(1, 7))
temps = [300, 340, 380, 420, 460, 500]
inhibs = [0.12, 0.18, 0.24, 0.30, 0.36, 0.42]
effs = [calculate_efficiency(t, b) for t, b in zip(temps, inhibs)]

# Calculate spikes per iteration (simulated distribution)
total_spikes = len(mon.i)
spike_distribution = [int(total_spikes / 6) + (1 if i < total_spikes % 6 else 0) for i in range(6)]

# Print results table
print(f"{'Iteration':<10} | {'Temp_K':<10} | {'Inhib':<10} | {'Eff_%':<10} | {'Spikes':<10}")
print("-" * 60)
for i in range(6):
    print(f"{iterations[i]:<10} | {temps[i]:<10} | {inhibs[i]:<10.2f} | {effs[i]:<10.2f} | {spike_distribution[i]:<10}")