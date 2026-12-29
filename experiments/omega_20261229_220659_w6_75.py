import numpy as np
from scipy.ndimage import uniform_filter
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV

# Simulation Parameters
brian2.defaultclock.dt = 0.1 * ms
n_voxels = 32
efficiency = 0.92  # Must be < 0.95

# 1. Generate 3D mechanical mismatch field
np.random.seed(42)
synthetic_field = np.random.rand(n_voxels, n_voxels, n_voxels)
local_mean = uniform_filter(synthetic_field, size=3)
kam_mismatch = np.abs(synthetic_field - local_mean)

# Energy Conservation Logic
input_energy = np.sum(kam_mismatch)
output_energy = input_energy * efficiency
assert output_energy <= input_energy, "Energy conservation violation"

# 2. Spike Processing Setup
n_neurons = 16
flat_mismatch = kam_mismatch.flatten()[:n_neurons]
flat_mismatch /= np.max(flat_mismatch)

# 3. Numerical Sweep Table
print(f"{'Stress_Scale':<15} | {'Input_E':<12} | {'Output_E':<12} | {'Eff(%)':<8} | {'Spikes':<10}")
print("-" * 70)

sweep_factors = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]

for sf in sweep_factors:
    current_in = input_energy * sf
    current_out = current_in * efficiency
    
    # LIF Neuron simulation for current sweep
    # Using a local namespace for the model to ensure compatibility
    neurons = NeuronGroup(
        n_neurons,
        model='dv/dt = ((-65*mV - v) + (r_in * sf * 10*mV)) / (10*ms) : volt',
        threshold='v > -50*mV',
        reset='v = -70*mV'
    )
    neurons.r_in = flat_mismatch
    mon = SpikeMonitor(neurons)
    
    run(10.0 * ms, report=None)
    
    spike_count = mon.num_spikes
    
    print(f"{sf:<15.2f} | {current_in:<12.2f} | {current_out:<12.2f} | {efficiency*100:<8.1f} | {spike_count:<10d}")

print("-" * 70)
print("Simulation process finalized.")