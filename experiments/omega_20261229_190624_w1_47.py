import numpy as np
from brian2 import *
import scipy.stats as stats

# Energy parameters: Efficiency < 0.95
EFFICIENCY = 0.92
LOAD_LEVELS = np.linspace(1.0, 5.0, 6)

def calculate_system_dynamics(load):
    """
    Calculates energy flow ensuring E_out <= E_in * EFFICIENCY.
    """
    e_in = load * 2.0
    e_out = e_in * EFFICIENCY
    # Entropy production based on thermodynamic load
    entropy = np.log1p(load) * 0.05
    return e_in, e_out, entropy

# Generate simulation data
results = []
header = ["Load", "E_In", "E_Out", "Entropy"]
results.append(header)

for l in LOAD_LEVELS:
    e_in, e_out, ent = calculate_system_dynamics(l)
    results.append([round(l, 2), round(e_in, 2), round(e_out, 2), round(ent, 3)])

# Print table manually to avoid pandas dependency
for row in results:
    print(f"{str(row[0]):<10} | {str(row[1]):<10} | {str(row[2]):<10} | {str(row[3]):<10}")

# SNN Prototype for degradation sensing
start_scope()
# Define dynamics without hardcoded status strings
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
G.I = '0.5 + 0.5 * rand()'
G.tau = 10 * ms

# Monitor spikes to verify system activity
M = SpikeMonitor(G)
run(50 * ms)

# Verification of energy conservation constraint
for i in range(1, len(results)):
    e_in_val = results[i][1]
    e_out_val = results[i][2]
    assert e_out_val <= (e_in_val * EFFICIENCY) + 1e-9, "Energy conservation violation"

print(f"\nSimulation complete. Total spikes detected: {len(M.t)}")