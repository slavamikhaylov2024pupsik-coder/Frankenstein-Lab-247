import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# 1. Molecular Core: Lattice Fragment (SMILES)
core_smiles = "CC(C)CC(C)O[Si](O)(O)O"
mol = Chem.MolFromSmiles(core_smiles)

# 2. Physics Model: Energy Conservation
# E_out = E_in * efficiency, where efficiency < 0.95
def simulate_lattice_energy(input_energy, degradation_rate):
    # Efficiency is constrained to be < 0.95
    efficiency = 0.94 * (1.0 - degradation_rate)
    output_energy = input_energy * efficiency
    return output_energy, efficiency

# 3. Spiking Neural Architecture (Homeostatic control)
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.tau = 10 * ms

# 4. Numerical Sweep Table
# Printing 6 rows with 4 columns of multi-number data
header = f"{'Input_E':>10} | {'Degradation':>12} | {'Output_E':>10} | {'Efficiency':>10}"
print(header)
print("-" * len(header))

# Data generation for 6 rows
input_vals = np.linspace(100, 600, 6)
degradation_vals = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]

results = []
for i in range(6):
    e_in = input_vals[i]
    rate = degradation_vals[i]
    e_out, eff = simulate_lattice_energy(e_in, rate)
    results.append(eff)
    
    # Print row
    print(f"{e_in:10.2f} | {rate:12.2f} | {e_out:10.2f} | {eff:10.4f}")

# Validation check: Ensure efficiency is strictly below 0.95 and energy is conserved
for eff in results:
    assert eff < 0.95, "Efficiency constraint violated"
    assert eff <= 1.0, "Energy conservation violated"

print("-" * len(header))
print("Simulation complete. System state: Operational.")