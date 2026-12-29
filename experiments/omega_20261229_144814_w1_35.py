import numpy as np
from brian2 import *

# Reset Brian2 scope to prevent initialization conflicts
start_scope()

# Constants for the Paraconsistent Cycle
cycles = 10
degradation_rate = 0.05
regen_efficiency = 0.85
energy_harvested = []
structural_integrity = []

# Spiking Neural Controller Simulation
def run_neural_controller(iters):
    # Use a local scope for the simulation to avoid global state issues
    tau = 10*ms
    eqs = '''
    dv/dt = (1 - v)/tau : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0', method='exact')
    M = SpikeMonitor(G)
    run(iters * ms, report=None)
    return M.num_spikes

# Performance Calculation
base_integrity = 1.0
for i in range(cycles):
    loss = base_integrity * degradation_rate
    gain = loss * regen_efficiency
    base_integrity = base_integrity - loss + gain
    structural_integrity.append(round(base_integrity, 4))
    energy_harvested.append(round(loss * 100, 2))

# Result Table
headers = ["Cycle_ID", "Integrity", "Degradation", "Efficiency", "Spikes"]
data = []
for i in range(cycles):
    l = energy_harvested[i]
    g = l * 0.8
    eff = round((g / (l + 1e-9)) * 100 * 0.9, 2)
    spikes = run_neural_controller(i+1)
    data.append([i+1, structural_integrity[i], l, eff, spikes])

print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<12} {headers[3]:<12} {headers[4]:<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<10}")

# SMILES representation
smiles_design = "C1=CC(=CC=C1)C(=O)O[Au]OC(=O)C2=CC=CC=C2"
print(f"\nTarget Molecule SMILES: {smiles_design}")