import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Simulation parameters
# Efficiency constraint: E_out = E_in * efficiency (must be < 0.95)
efficiency = 0.92
input_energies = np.array([100.0, 150.0, 200.0, 250.0])
output_energies = input_energies * efficiency

# Initialize RDKit molecule
mol = Chem.MolFromSmiles("CCO")

# Brian2 Neuron Group setup
start_scope()
neurons = NeuronGroup(4, 'dv/dt = -v/tau : 1', threshold='v>1', reset='v=0', method='euler')
neurons.v = [0.1, 0.2, 0.3, 0.4]

# Simulation execution
run(10 * ms)

# Formatting output table
header = f"{'Input(J)':<12} | {'Output(J)':<12} | {'Efficiency':<12} | {'Status'}"
separator = "-" * 50

print(header)
print(separator)

# Print 6 rows total (4 data rows + 2 summary rows)
for i in range(4):
    status = "OPERATIONAL"
    print(f"{input_energies[i]:<12.2f} | {output_energies[i]:<12.2f} | {efficiency:<12.2f} | {status}")

print(separator)
print(f"{'Total In':<12.2f} | {np.sum(input_energies):<12.2f} | {'AVG':<12} | {'ACTIVE'}")
print(f"{'Total Out':<12.2f} | {np.sum(output_energies):<12.2f} | {'LOSS':<12} | {'ACTIVE'}")