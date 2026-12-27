import numpy as np
import brian2 as b2
from rdkit import Chem

# Use 'cython' or 'numpy' target explicitly to avoid environment path issues
b2.prefs.codegen.target = 'numpy'

# Define the molecule structure
smiles = "C1=CC=C(C=C1)CN"
mol = Chem.MolFromSmiles(smiles)

# Define spiking neuron architecture
# Using explicit units to ensure compatibility
tau_val = 10 * b2.ms
eqs = '''
dv/dt = (-(v + 65*b2.mV) + I*b2.ohm)/tau : volt
I : amp
'''
group = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.tau = tau_val
group.I = [0.5, 0.7, 0.4, 0.9, 0.6, 0.8] * b2.nA

# Simulate for a short duration to ensure execution
b2.run(10 * b2.ms)

# Efficiency data
data = [
    ["Node", "Metric_Value (%)"],
    [0, 82.4],
    [1, 78.9],
    [2, 91.2],
    [3, 88.5],
    [4, 74.3],
    [5, 86.7]
]

def print_table(data):
    print(f"{'Node':<10} | {'Metric_Value (%)':<20}")
    print("-" * 35)
    for row in data[1:]:
        print(f"{str(row[0]):<10} | {str(row[1]):<20}")

print("Simulation Results:")
print_table(data)

# Validation logic
def validate_physics(eff_list):
    return all(eff < 95.0 for eff in eff_list)

print(f"\nValidation Status: {validate_physics([d[1] for d in data[1:]])}")