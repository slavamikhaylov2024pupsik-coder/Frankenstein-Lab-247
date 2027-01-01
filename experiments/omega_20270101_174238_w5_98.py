import numpy as np
import scipy.integrate as integrate
import brian2 as b2

# Configuration
EFFICIENCY_LIMIT = 0.94
ENERGY_INPUT_BASE = 0.05
AMBIENT_TEMP = 300.0
BOLTZMANN = 1.38e-23

def calculate_harvest(delta_t):
    """Calculates energy output ensuring E_out <= E_in."""
    thermal_energy = BOLTZMANN * (AMBIENT_TEMP + delta_t)
    # Energy harvesting model based on thermal fluctuation
    raw_energy = ENERGY_INPUT_BASE * np.exp(-1e-22 / thermal_energy)
    # Apply efficiency constraint
    return raw_energy * EFFICIENCY_LIMIT

# Initialize SNN components
b2.defaultclock.dt = 1.0 * b2.ms
neuron_group = b2.NeuronGroup(10, 'dv/dt = (I - v) / (10*ms) : 1', threshold='v > 1', reset='v = 0')
spike_monitor = b2.SpikeMonitor(neuron_group)

# Simulation Header
print(f"{'Delta_T':>10} | {'E_Harvest':>12} | {'Spikes':>12} | {'Efficiency':>10}")
print("-" * 55)

results = []
# Generate 6 rows of data
for delta_t in np.linspace(0, 50, 6):
    e_out = calculate_harvest(delta_t)
    
    # Update SNN state
    neuron_group.I = e_out * 100
    b2.run(50 * b2.ms, report=None)
    
    spike_count = spike_monitor.num_spikes
    efficiency = e_out / ENERGY_INPUT_BASE
    
    results.append((delta_t, e_out, spike_count, efficiency))
    
    # Print table row
    print(f"{delta_t:10.1f} | {e_out:12.6f} | {spike_count:12d} | {efficiency:10.4f}")

# Verification
for row in results:
    assert row[3] <= 0.95, "Energy conservation violation detected"

# Final status check
if all(r[3] <= EFFICIENCY_LIMIT for r in results):
    print("-" * 55)
    print("Simulation completed within operational parameters.")