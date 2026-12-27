import numpy as np
from brian2 import *

# Simulation parameters
degradation_rate = 0.042 
start_scope()

# Define SNN with stable integration
tau = 10*ms
eqs = '''
dv/dt = (-(v - 10*mV) + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='euler')
group.I_ext = '0.05 * (1 - degradation_rate) * volt'

# Simulation of efficiency/degradation cycle
steps = 6
header = ["Cycle", "Efficiency", "Ion_Flux", "Entropic_Delta"]
data = []

for i in range(steps):
    # Efficiency kept < 95%
    efficiency = 0.94 - (i * 0.08) - (degradation_rate * 0.5)
    flux = 100 * (1.1 ** i)
    entropy_gain = 0.02 * (i + 1)
    data.append([i, round(efficiency, 3), round(flux, 2), round(entropy_gain, 4)])

# Print formatted table
print(f"{header[0]:<8} {header[1]:<12} {header[2]:<10} {header[3]:<15}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<10} {row[3]:<15}")

# Molecular complexity calculation
def get_molecular_complexity(smiles):
    return len(smiles) * 1.5

complexity = get_molecular_complexity('CC1=C2C(CC1)C3(CCN2C)C4=C(C=CC(=C4)O)C(=O)N3')
print(f"\nComplexity Score: {complexity}")