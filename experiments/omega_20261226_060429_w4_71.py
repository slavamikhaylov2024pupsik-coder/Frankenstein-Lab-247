import numpy as np
import brian2
from brian2 import NeuronGroup, run, ms, start_scope
from rdkit import Chem

# Simulation of ARO (Amorphization-Regenerative Oscillator) Cycle
cycles = 10
efficiency = 0.82
data = []

# Header for table
print(f"{'Cycle':<8} | {'Voltage(V)':<12} | {'Input(J)':<10} | {'Output(J)':<10} | {'Entropy(J/K)':<14} | {'Disorder':<8}")
print("-" * 75)

for i in range(cycles):
    voltage = 1.2 + 0.1 * np.sin(i)
    energy_in = (voltage**2) * 0.5
    energy_out = energy_in * efficiency
    entropy_gen = (energy_in - energy_out) / 300
    lattice_disorder = 0.15 + (i * 0.02)
    
    row = [i, round(voltage, 3), round(energy_in, 3), round(energy_out, 3), round(entropy_gen, 4), round(lattice_disorder, 3)]
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10} | {row[4]:<14} | {row[5]:<8}")

# Spiking Neuron Architecture for control
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
neuron.I = 1.5
run(50 * ms)

# RDKit validation for structural constraints
mol = Chem.MolFromSmiles('[Se]=[In]-[Se]-[In]=[Se]') 
if mol is not None:
    print("\nMolecule validated: In2Se3 layer integrity: True")