import numpy as np
from brian2 import *

def calculate_efficiency(nodes, flux_loss):
    entropy_gain = np.log1p(nodes / 1000)
    efficiency = (1.0 - flux_loss) * np.exp(-0.05 * entropy_gain)
    return efficiency * 100

# Use a simpler scope management to avoid initialization conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Reduced neuron count for stability in restricted environments
group = NeuronGroup(100, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand() * 5'

header = f"{'Flux_Coeff':<15} | {'Nodes':<10} | {'Entropy':<10} | {'Stability':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

# Ensure efficiency < 95% as requested
for flux in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
    eff = calculate_efficiency(363168, flux)
    row = f"{flux:<15.2f} | {363168:<10} | {np.log(363168/1000):<10.3f} | {1-flux:<10.2f} | {eff:<10.3f}"
    print(row)

smiles = "c1ccccc1-O-CCO-c2ccccc2"
print(f"\nTarget Molecule SMILES: {smiles}")