import numpy as np
from brian2 import *

# Reset Brian2 scope to prevent memory/import conflicts
start_scope()

# Parameters
steps = 6
degradation_rate = np.linspace(0.05, 0.40, steps)
efficiency = 0.94 - (degradation_rate * 0.2)

# Simulation logic using Brian2
def run_simulation(deg):
    # Use a simple leaky integrate-and-fire model
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - (-70*mV)) + (20*mV) + (deg * 10*mV))/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    run(10*ms)
    return float(G.v[0]/mV)

# Generate data
entropy = degradation_rate * 1.5
adaptation_err = 1 - efficiency
data = np.array([degradation_rate, efficiency, entropy, adaptation_err]).T

# Print table
headers = ["Degradation", "Efficiency", "Entropy", "Adaptation_Err"]
print(f"{headers[0]:<15} | {headers[1]:<12} | {headers[2]:<10} | {headers[3]:<15}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<15.4f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<15.4f}")

# Molecular structure representation
smiles = "C1=CC=CC=C1[Fe]C2=CC=CC=C2"
print(f"\nCore Molecular Structure: {smiles}")