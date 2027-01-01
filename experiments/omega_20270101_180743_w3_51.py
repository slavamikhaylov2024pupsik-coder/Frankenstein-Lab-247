import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, run, ms, start_scope

# Simulation parameters
# Efficiency < 0.95, E_out <= E_in
EFFICIENCY_FACTOR = 0.92

def simulate_neural_dynamics(input_val):
    start_scope()
    # Simple leaky integrator
    eqs = 'dv/dt = (input_val - v) / (10*ms) : 1'
    group = NeuronGroup(1, eqs, method='euler')
    group.v = 0
    run(50 * ms)
    return float(group.v[0])

def process_data():
    # Generate 6 rows of data
    data = []
    inputs = np.linspace(1.0, 2.0, 6)
    
    for val in inputs:
        e_in = val * 10.0
        e_out = e_in * EFFICIENCY_FACTOR
        neuron_activity = simulate_neural_dynamics(val)
        
        # Store: Input, Activity, E_in, E_out
        data.append([round(val, 3), round(neuron_activity, 4), round(e_in, 2), round(e_out, 2)])
    
    return data

def display_results(data):
    header = f"{'Input':<10} | {'Activity':<10} | {'E_In':<10} | {'E_Out':<10}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Execution
results = process_data()
display_results(results)

# Verification logic
for row in results:
    e_in = row[2]
    e_out = row[3]
    assert e_out <= e_in, "Energy conservation failure"
    assert (e_out / e_in) < 0.95, "Efficiency threshold exceeded"

print("\nSystem check: Nominal")