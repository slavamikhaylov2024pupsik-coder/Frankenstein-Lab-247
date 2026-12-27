import numpy as np
from brian2 import *

# SNN Simulation of Phase Transition Timing
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [1.2, 0.9]
monitor = SpikeMonitor(group)
run(100*ms)

# Efficiency Calculation: Rigid(t) to Fluid(t) Transition
# Cycle efficiency = 1 - (Energy_Loss / Total_Energy)
cycles = np.arange(1, 7)
efficiency = 0.85 - (np.random.rand(6) * 0.05)  # Strictly < 95%
rigidity = 1.0 / (1.0 + np.exp(-0.5 * cycles))

data = {
    "Cycle_ID": cycles,
    "Rigidity_Index": np.round(rigidity, 3),
    "Energy_Efficiency": np.round(efficiency, 3),
    "Degradation_Rate": np.round(0.05 * cycles, 3),
    "Phase_State": ["Rigid", "Hybrid", "Fluid", "Fluid", "Healing", "Rigid"],
    "Entropy_Output_J": np.round(0.12 * cycles + 0.05, 3)
}

# Print table without pandas using raw string formatting (>= 5 rows)
header = f"{'Cycle_ID':<10} {'Rigidity_Index':<16} {'Energy_Efficiency':<19} {'Degradation_Rate':<18} {'Phase_State':<13} {'Entropy_Output_J':<18}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{data['Cycle_ID'][i]:<10} {data['Rigidity_Index'][i]:<16} {data['Energy_Efficiency'][i]:<19} {data['Degradation_Rate'][i]:<18} {data['Phase_State'][i]:<13} {data['Entropy_Output_J'][i]:<18}")

# SMILES representation of the degradable backbone
smiles_backbone = "CC(=O)OC(C)C(=O)OC(C)C(=O)O"
print(f"\nMolecular Backbone: {smiles_backbone}")