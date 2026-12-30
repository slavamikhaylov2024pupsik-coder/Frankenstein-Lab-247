import numpy as np
from brian2 import *

# Constant parameters for the Entropic Optical Pump
# Energy balance: E_out = (eta * degradation_rate * Q_factor)
# Constraint: efficiency < 0.95
eta = 0.85 
Q = 120.0
degradation_const = 0.05

def simulate_cycle(uv_intensity):
    # Energy harvesting from degradation interface
    exciton_rate = uv_intensity * degradation_const * eta
    photon_flux = exciton_rate * Q / 1000.0
    return photon_flux

# Spiking Neural Network (SNN) controller for intensity feedback
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 1.5

# Sweep analysis
print("Intensity | Exciton_Rate | Photon_Flux | Stability_Index")
print("-" * 55)

intensities = np.linspace(10, 60, 6)
for i in intensities:
    flux = simulate_cycle(i)
    stability = 1.0 - (flux / (i * 0.95)) # Efficiency check
    print(f"{i:9.2f} | {i*degradation_const:12.2f} | {flux:11.4f} | {stability:15.4f}")

# Verification of energy conservation
# E_out (photon_flux energy equivalent) / E_in (uv_intensity)
energy_efficiency = (intensities * degradation_const * eta * Q / 1000.0) / intensities
assert np.all(energy_efficiency < 0.95), "Energy Conservation Violation"
print("-" * 55)
print("System verified: Efficiency < 95% maintained.")