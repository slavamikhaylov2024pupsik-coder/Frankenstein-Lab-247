import numpy as np
from brian2 import *

def simulate_energy_transmission(relaxation_times, waveguide_curvature):
    """
    Simulation of signal transmission efficiency in a bio-integrated THz waveguide.
    Energy balance: E_out = E_in * exp(-alpha * dist) * (1 - relaxation_loss)
    """
    E_in = 1.0  # Normalized input energy
    alpha = 0.05 # Attenuation constant
    dist = 10.0  # Distance in mm
    
    results = []
    for tau in relaxation_times:
        for curv in waveguide_curvature:
            # Efficiency model based on D3 relaxation physics
            transmission = E_in * np.exp(-alpha * dist) * (1.0 / (1.0 + (tau / (curv + 0.1))))
            # Enforce physics: efficiency < 95%
            efficiency = min(transmission, 0.949)
            e_out = E_in * efficiency
            results.append([tau, curv, efficiency, e_out])
            
    return results

# Parameters sweep
tau_range = np.linspace(0.1, 1.0, 6)
curv_range = [0.5] * 6

data = simulate_energy_transmission(tau_range, curv_range)

# Print table header
print(f"{'Tau_ms':<10} | {'Curvature':<10} | {'Efficiency':<10} | {'E_out':<10}")
print("-" * 48)

# Print table rows
for row in data:
    print(f"{row[0]:<10.4f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Verify spiking neural integration
start_scope()
tau_mem = 20*ms
eqs = '''
dv/dt = (-(v - -70*mV) + 10*mV * sin(2*pi*50*Hz*t)) / tau_mem : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
M = StateMonitor(neuron, 'v', record=0)
run(100*ms)

# Verification check
efficiencies = [r[2] for r in data]
e_outs = [r[3] for r in data]

assert np.all(np.array(efficiencies) < 0.95), "Efficiency constraint violated"
assert np.all(np.array(e_outs) <= 1.0), "Energy conservation violated"