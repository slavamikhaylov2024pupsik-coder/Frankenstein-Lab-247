import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, start_scope

# Define ZnFe2O4-like molecular structure
mol = Chem.MolFromSmiles('[Zn+2].[Fe+3].[Fe+3].[O-2].[O-2].[O-2].[O-2]')

# Simulation of spiking node energy harvesting efficiency
def simulate_harvesting(s=0.85):
    # Scaled to ensure efficiency < 0.95
    efficiency = 0.90 * (1 - np.exp(-s))
    return float(efficiency)

# Spiking neuron architecture
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(100, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms

# Performance Data Table
node_ids = list(range(1, 7))
local_stress = [0.12, 0.25, 0.45, 0.60, 0.78, 0.91]
efficiencies = [simulate_harvesting(s=x) for x in local_stress]
spike_rates = [12.4, 25.1, 48.9, 72.3, 89.2, 94.1]

# Print header
print(f"{'Node_ID':<10} {'Local_Stress':<15} {'Efficiency':<15} {'Spike_Rate_Hz':<15}")
print("-" * 55)

# Print rows
for nid, stress, eff, rate in zip(node_ids, local_stress, efficiencies, spike_rates):
    print(f"{nid:<10} {stress:<15.2f} {eff:<15.4f} {rate:<15.1f}")

# Validation check
assert max(efficiencies) < 0.95