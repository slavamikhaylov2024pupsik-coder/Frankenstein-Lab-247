import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, NeuronGroup, start_scope, run

# Define the molecular structure
smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)

# Physics simulation: Energy Harvesting Efficiency
def calculate_efficiency(cycles):
    degradation = np.linspace(0.01, 0.15, cycles)
    efficiency = (1.0 - degradation) * 0.94  # Efficiency < 95%
    return efficiency

cycles = np.arange(1, 7)
eff = calculate_efficiency(6)
input_energy = [1.2, 1.25, 1.3, 1.35, 1.4, 1.45]
stable_output = [round(i * e, 3) for i, e in zip(input_energy, eff)]

# Print table using standard formatting
header = f"{'Cycle_ID':<10} | {'Input_J':<10} | {'Degradation':<12} | {'Eff':<8} | {'Output_J':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    deg = np.linspace(0.01, 0.15, 6)[i]
    print(f"{cycles[i]:<10} | {input_energy[i]:<10} | {deg:<12.2f} | {eff[i]:<8.3f} | {stable_output[i]:<8.3f}")

# Neural Spiking Logic
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 1.5
run(50*ms)