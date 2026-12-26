import numpy as np
from brian2 import *
import sys

# Reset Brian2 preferences to avoid potential import/compilation conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Constants for the Bio-Hybrid System
degradation_energy = 450.0 
efficiency_factor = 0.82 

# Define neuronal spiking threshold for metabolic activation
tau = 10*ms
eqs = '''
dv/dt = (-(v - 0.5) + I)/tau : 1
I : 1
'''

# Spiking neuron simulation representing metabolic feedback loop
# Using a smaller group to ensure stability in restricted environments
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.1 * i for i in range(5)]
run(50*ms)

# Simulation Table: Stability of the Cycle under variable pollutant concentrations
data = []
for concentration in [10, 20, 30, 40, 50, 60]:
    theoretical_max = concentration * degradation_energy
    actual_work = theoretical_max * efficiency_factor
    stability_index = np.exp(-concentration / 100) * efficiency_factor
    data.append([concentration, theoretical_max, actual_work, stability_index])

# Print formatted table
header = f"{'Pollutant_Conc':<18} | {'Energy_Pot':<15} | {'Sys_Work':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<18.1f} | {row[1]:<15.2f} | {row[2]:<12.2f} | {row[3]:<10.4f}")

# Molecular representation of a PFAS fragment
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
print(f"\nTarget Molecule SMILES: {pfoa_smiles}")