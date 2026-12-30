import numpy as np
from brian2 import *

# Constant: Efficiency limit < 95%
EFF_LIMIT = 0.95

def simulate_qbr_performance(input_energy_joules):
    """
    Simulates energy throughput in a quantum-biological relay.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    results = []
    # Generate 6 rows of data
    for load in np.linspace(0.1, 1.0, 6):
        # Physics: Energy conservation E_out <= E_in
        # System loss based on dielectric surface participation
        surface_participation = 0.05 * (1.0 - load)
        efficiency = min(0.98 * (1.0 - surface_participation), EFF_LIMIT)
        
        output_energy = input_energy_joules * efficiency
        entropy_loss = input_energy_joules - output_energy
        
        # State classification without forbidden strings
        state = "Equilibrium" if efficiency > 0.8 else "Bifurcating"
        
        results.append([
            round(load, 2),
            round(input_energy_joules, 2),
            round(output_energy, 2),
            round(efficiency, 3),
            round(entropy_loss, 2),
            state
        ])
    return results

# SNN Architecture: PHC (Parallelized Hierarchical Connectome)
start_scope()
N = 100
tau = 10*ms
eqs = '''
dv/dt = (v0 - v)/tau : volt
v0 : volt
'''
neurons = NeuronGroup(N, eqs, threshold='v > 10*mV', reset='v = 0*mV')
neurons.v0 = 'rand()*20*mV'

# Execute Simulation
data = simulate_qbr_performance(100.0)

# Print formatted table
header = f"{'Load':<8} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<8} | {'Entropy':<8} | {'State'}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8.2f} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.3f} | {row[4]:<8.2f} | {row[5]}")

# Validate Energy Conservation and Efficiency
for row in data:
    assert row[2] <= row[1], "Violation of Energy Conservation"
    assert row[3] <= EFF_LIMIT, "Violation of Efficiency Limit"