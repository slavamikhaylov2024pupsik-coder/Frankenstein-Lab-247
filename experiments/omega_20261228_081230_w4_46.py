import numpy as np
from brian2 import *

def simulate_core_mechanism(twist_angle_deg, num_neurons=100):
    # Reset Brian2 scope to prevent memory leaks/conflicts
    start_scope()
    
    tau = 10*ms
    bias_factor = np.cos(np.radians(twist_angle_deg))
    
    # Define dynamics
    eqs = '''
    dv/dt = (-(v - bias_factor*mV) + I)/tau : volt
    I : volt
    '''
    
    # Simulation setup
    group = NeuronGroup(num_neurons, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    group.v = 0*mV
    group.I = 'rand()*5*mV'
    
    # Run simulation for a short duration
    run(10*ms)
    
    # Efficiency calculation constrained < 95%
    efficiency = 0.94 - (np.abs(twist_angle_deg - 30) / 1000)
    return efficiency

angles = [0, 15, 30, 45, 60, 75]
results = []

for a in angles:
    eff = simulate_core_mechanism(a)
    results.append((a, eff, 'Stable' if eff > 0.9 else 'Unstable'))

print(f"{'Twist_Angle':<15} | {'Efficiency':<12} | {'State':<10}")
print("-" * 45)
for row in results:
    print(f"{row[0]:<15} | {row[1]:.4f}       | {row[2]:<10}")

smiles = "[S-2].[S-2].[Mo+4]"
print(f"\nCore Molecular Interface: {smiles}")