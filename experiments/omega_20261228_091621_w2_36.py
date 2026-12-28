import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_system():
    # Define neuron group with explicit units
    start_scope()
    tau = 10 * ms
    degradation_rate = 0.042
    
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I = degradation_rate * rand() * 10 : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    group.v = 0
    
    data = []
    # Simulation loop
    for t in range(50):
        run(1 * ms)
        v_mean = np.mean(group.v)
        output_power = v_mean * 0.88
        data.append([t, degradation_rate, v_mean, output_power])
        
    return data

results = simulate_system()

# Print table
print(f"{'Time':<10} | {'Degradation':<12} | {'Voltage':<10} | {'Power_W':<10}")
print("-" * 50)
for row in results[::10]:
    print(f"{row[0]:<10} | {row[1]:<12.3f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# SMILES representation
polymer_site = "C(C)C(=O)C(C)C" 
print(f"\nActive Catalyst SMILES: {polymer_site}")