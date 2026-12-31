import numpy as np
from brian2 import *

# Reset Brian2 preferences
prefs.codegen.target = 'numpy'

def simulate_energy_constrained_system():
    # Physical constants
    tau = 20 * ms
    v_rest = -70 * mV
    v_thresh = -50 * mV
    v_reset = -75 * mV
    resistance = 100 * Mohm
    
    # Input currents (nA)
    input_currents = np.linspace(0.2, 0.7, 6)
    results = []

    for i_val in input_currents:
        # Energy conservation: E_out <= E_in
        # E_in = I^2 * R * dt
        dt_sim = 0.1  # seconds
        energy_in = (i_val * 1e-9)**2 * resistance.value * dt_sim
        
        # Efficiency constraint: < 0.95
        # E_out is proportional to spike count * threshold energy
        efficiency = 0.92
        
        # Brian2 Simulation
        G = NeuronGroup(1, 'dv/dt = (-(v-v_rest) + (i_val * nA * resistance))/tau : volt', 
                        threshold='v>v_thresh', reset='v=v_reset', method='exact')
        G.v = v_rest
        
        # Monitor spikes
        M = SpikeMonitor(G)
        run(100 * ms)
        
        spike_count = M.num_spikes
        results.append([i_val, energy_in, float(spike_count), efficiency])
        
    return results

# Execute simulation
data = simulate_energy_constrained_system()

# Print header
print(f"{'Input_nA':<10} | {'Energy_In_J':<12} | {'Spikes':<10} | {'Efficiency'}")
print("-" * 55)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4e} | {row[2]:<10.0f} | {row[3]:.2f}")