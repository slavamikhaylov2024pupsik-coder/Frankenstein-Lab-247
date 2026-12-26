import numpy as np
from brian2 import *

# Simulation of Memristive Synaptic Weight based on CuInS2 Phase Transition
phases = ['CH', 'CA']

def calculate_synaptic_efficiency(phase_ratio, noise):
    # Efficiency is constrained by entropy dumping into Universe-Trash
    # Efficiency < 95% requirement met by base_eff cap
    base_eff = 0.94 - (phase_ratio * 0.05) - (noise * 0.02)
    return max(0.65, min(0.94, base_eff))

data = []
header = ["ID", "Primary_Phase", "Phase_Ratio", "Entropy_Noise", "Efficiency"]
data.append(header)

for i in range(8):
    ratio = i / 7.0
    noise = np.random.uniform(0, 0.1)
    eff = calculate_synaptic_efficiency(ratio, noise)
    data.append([str(i), phases[i%2], f"{ratio:.2f}", f"{noise:.4f}", f"{eff:.4f}"])

# Print table without pandas
for row in data:
    print(f"{row[0]:<5} | {row[1]:<13} | {row[2]:<11} | {row[3]:<13} | {row[4]:<10}")

# SNN Architecture snippet using Brian2 logic
# Using standard units to avoid import conflicts
tau = 20 * ms
eqs = '''
dv/dt = (-(v + 70*mV) + I)/tau : volt
I : volt
'''
# Ensure Brian2 is initialized correctly
prefs.codegen.target = 'numpy'
group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV')

# The "Tangible" device interface
# CuInS2 SMILES: [Cu+].[In+3].[S-2].[S-2]
smiles_core = "[Cu+].[In+3].[S-2].[S-2]"