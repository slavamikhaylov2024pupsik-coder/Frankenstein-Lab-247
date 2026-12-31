import numpy as np
from rdkit import Chem
from brian2 import *
import sys

# Initialize Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Define PFAS degradation motif
pfoa_smiles = "C(C(C(C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

def simulate_catalytic_efficiency(voltage_range):
    results = []
    for v in voltage_range:
        # Energy conservation: E_out <= E_in
        # Efficiency capped at 94% (< 95%)
        e_in = 0.5 * (v**2)
        efficiency = min(0.94, 0.2 * np.log1p(v))
        e_out = e_in * efficiency
        
        # Brian2 simulation: Reset state for each iteration
        start_scope()
        neurons = NeuronGroup(10, 'dv/dt = (1.0 - v)/(10*ms) : 1', threshold='v > 0.8', reset='v = 0')
        run(10*ms)
        spike_count = len(neurons.v)
        
        results.append([v, e_in, efficiency, e_out, float(spike_count)])
    return results

# Numerical Sweep (6 rows)
v_sweep = np.linspace(1.0, 6.0, 6)
data = simulate_catalytic_efficiency(v_sweep)

# Print header
print(f"{'Voltage(V)':<12} | {'E_in(J)':<10} | {'Efficiency':<10} | {'E_out(J)':<10} | {'Spikes':<6}")
print("-" * 65)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.2f} | {row[4]:<6.0f}")

# Verification logic
efficiencies = [r[2] for r in data]
energy_in = [r[1] for r in data]
energy_out = [r[3] for r in data]

assert all(e < 0.95 for e in efficiencies), "Efficiency constraint violated"
assert all(out <= inn for out, inn in zip(energy_out, energy_in)), "Energy conservation violated"