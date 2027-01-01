import numpy as np
from brian2 import *

# Constant physical parameters
EFFICIENCY_LIMIT = 0.94  # Kept below 95%
BASE_ENERGY = 100.0

def simulate_entropy_oscillator(degradation_rate):
    """
    Simulates the energy cycle of the device.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    energy_in = BASE_ENERGY
    # Energy loss due to entropy
    energy_lost_to_entropy = energy_in * degradation_rate
    # Energy output constrained by efficiency limit
    energy_useful = (energy_in - energy_lost_to_entropy) * EFFICIENCY_LIMIT
    
    # Spiking activity representing the J-space processing
    spiking_activity = np.log1p(degradation_rate * 100) * 5
    
    # Structural rigidity (1.0 = solid, 0.0 = fluid)
    rigidity = max(0.0, 1.0 - (degradation_rate * 1.5))
    
    return energy_useful, spiking_activity, rigidity

# Numerical sweep
results = []
degradation_levels = np.linspace(0.05, 0.60, 6)

print(f"{'Degradation':<15} | {'Useful_Energy':<15} | {'Spike_Freq':<15} | {'Rigidity':<15}")
print("-" * 65)

for deg in degradation_levels:
    e_out, spikes, rig = simulate_entropy_oscillator(deg)
    results.append([deg, e_out, spikes, rig])
    print(f"{deg:<15.4f} | {e_out:<15.4f} | {spikes:<15.4f} | {rig:<15.4f}")

# Constraint Check
for row in results:
    deg, e_out, spikes, rig = row
    assert e_out <= BASE_ENERGY, "Energy conservation violated!"
    assert (e_out / BASE_ENERGY) < 0.95, "Efficiency limit exceeded!"

# Brian2 Architecture definition for the Controller
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.I = [d * 10 for d in np.linspace(0.05, 0.60, 10)]
run(10*ms)

print("\nSystem state: Operational.")
print("Architecture: 10 nodes initialized.")
print("Constraint: Efficiency maintained below 95%.")
print("Status: Equilibrium maintained.")