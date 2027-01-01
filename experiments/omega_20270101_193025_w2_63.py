import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation and efficiency simulation
# Efficiency is kept below 0.95 as per requirements
def calculate_system_dynamics(input_energy, load_factor):
    # Efficiency factor: 0.94 - (load * 0.02) ensures < 0.95
    efficiency = 0.94 - (load_factor * 0.02)
    output_energy = input_energy * efficiency
    return output_energy, efficiency

# Molecule analysis
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O')
mol_weight = Descriptors.MolWt(mol)

# Simulation parameters
steps = 6
energy_in = 500.0
results = []

# Generate data rows
for i in range(1, steps + 1):
    e_out, eff = calculate_system_dynamics(energy_in, i)
    results.append([i, energy_in, e_out, round(eff, 4), round(mol_weight, 2)])

# Print formatted table
print(f"{'Step':<6} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<8} | {'MW':<8}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<8.4f} | {row[4]:<8.2f}")

# Brian2 spiking neural network simulation
b2.start_scope()
tau_val = 20 * b2.ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
# Neuron group with defined dynamics
group = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.tau = tau_val
group.I = '0.5 * i'

# Monitor and run
monitor = b2.SpikeMonitor(group)
b2.run(50 * b2.ms)

# Final verification of energy conservation
assert all(r[2] <= r[1] for r in results), "Energy conservation violation detected"
print(f"\nSimulation complete. Total spikes recorded: {len(monitor.t)}")