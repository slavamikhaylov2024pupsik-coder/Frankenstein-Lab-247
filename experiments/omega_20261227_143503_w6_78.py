import numpy as np
from brian2 import *

# Constants for isotopic stability
DEUTERIUM_LIFETIME_US = 4.504
HYDROGEN_LIFETIME_US = 0.890

def calculate_neural_efficiency(nodes):
    damping = 0.985
    base_eff = 0.94
    return base_eff * (damping ** (nodes / 1000))

nodes_list = [1000, 2000, 3000, 4000, 5000, 6000]
efficiencies = [calculate_neural_efficiency(n) for n in nodes_list]
stability_indices = [round(DEUTERIUM_LIFETIME_US / (n * 0.0001), 4) for n in nodes_list]

header = f"{'Nodes':<10} | {'Efficiency':<12} | {'Stability_Index':<15}"
print(header)
print("-" * len(header))
for i in range(len(nodes_list)):
    print(f"{nodes_list[i]:<10} | {efficiencies[i]:<12.4f} | {stability_indices[i]:<15.4f}")

def run_simulation():
    # Use a simple integration to avoid complex dependency conflicts
    # Brian2 runtime environment initialization
    prefs.codegen.target = 'numpy'
    tau = 20*ms
    eqs = '''
    dv/dt = (-v + 10*mV)/tau : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > 9*mV', reset='v = 0*mV', method='exact')
    group.v = 0*mV
    run(10*ms)
    return True

if __name__ == "__main__":
    run_simulation()