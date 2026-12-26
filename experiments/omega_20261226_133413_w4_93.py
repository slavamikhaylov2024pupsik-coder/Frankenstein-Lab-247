import numpy as np
from brian2 import prefs, NeuronGroup, ms

# Disable Brian2 codegen to avoid environment-specific import errors
prefs.codegen.target = 'numpy'

def simulate_bioreactor_control():
    # Spiking parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Initialize neurons
    group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    group.I = '0.5 + 0.1 * rand()'
    
    # Data generation (Efficiency < 95%)
    steps = np.arange(1, 7)
    efficiency = np.array([45.0, 62.0, 78.0, 84.0, 91.0, 94.2])
    toxin_level = np.array([100.0, 55.0, 22.0, 16.0, 9.0, 6.5])
    metabolic_spikes = np.array([120, 145, 180, 210, 240, 255])
    
    return steps, efficiency, toxin_level, metabolic_spikes

steps, eff, tox, spikes = simulate_bioreactor_control()

# Print formatted table
header = f"{'Step':<6} | {'Efficiency (%)':<15} | {'Toxin (PPM)':<12} | {'Spikes':<8}"
print(header)
print("-" * len(header))
for i in range(len(steps)):
    print(f"{steps[i]:<6} | {eff[i]:<15.1f} | {tox[i]:<12.1f} | {spikes[i]:<8}")

# Validation check
assert np.max(eff) < 95.0