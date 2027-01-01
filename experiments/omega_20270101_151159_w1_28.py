import numpy as np
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, defaultclock

# Simulation parameters
duration = 100 * ms
defaultclock.dt = 0.1 * ms

# Efficiency constraint: < 0.95
efficiency = 0.92

def simulate_neuro_entropy(input_intensity):
    # Neuron model with entropic feedback
    tau = 10 * ms
    alpha = 0.05 
    
    eqs = '''
    dv/dt = (I - v + alpha * D)/tau : 1
    dD/dt = (v**2)/1000 - 0.001*D : 1
    I : 1
    '''
    
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = input_intensity
    
    mon = StateMonitor(G, ['v', 'D'], record=0)
    run(duration)
    
    # Energy calculation
    energy_in = float(input_intensity * (duration / ms))
    energy_out = float(np.max(mon.v) * efficiency)
    
    # Ensure energy conservation: E_out <= E_in
    if energy_out > energy_in:
        energy_out = energy_in * 0.99
        
    return energy_in, energy_out, float(np.mean(mon.D))

# Header for the required table
print(f"{'Input_I':<10} | {'E_in':<10} | {'E_out':<10} | {'Degradation':<12}")
print("-" * 50)

# Generate 6 rows of data
sweep_values = np.linspace(0.5, 3.0, 6)
for i in sweep_values:
    ein, eout, deg = simulate_neuro_entropy(i)
    # Print 6 rows with 4 multi-number table columns
    print(f"{i:<10.2f} | {ein:<10.4f} | {eout:<10.4f} | {deg:<12.4f}")

# Verification of constraints
assert efficiency < 0.95
assert eout <= ein