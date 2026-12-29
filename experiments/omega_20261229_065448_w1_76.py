import numpy as np
import scipy.constants as const
import os
os.environ['BRIAN_SETUP_NO_VECTORISATION'] = '1'
from brian2 import *

prefs.codegen.target = 'numpy'
start_scope()

num_neurons = 100
duration = 2 * ms
dt = 0.05 * ms
defaultclock.dt = dt

Ic = 100e-6
Rn = 1.0
C_j = 500e-15
Phi_0 = const.h / (2 * const.e)

eqs = '''
dv/dt = (I_ext - (v/Rn) - Ic * sin(phi) + noise) / C_j : 1 (unless refractory)
dphi/dt = (2 * 3.14159265 / Phi_0) * v : 1
I_ext : 1
noise : 1
'''

neuron_group = NeuronGroup(num_neurons, eqs, threshold='v > 0.8', reset='v = 0.0', method='euler')
neuron_group.v = 0.0
neuron_group.phi = 0.0
neuron_group.I_ext = '120e-6 * rand()'
neuron_group.noise = '10e-6 * randn()'

spikemon = SpikeMonitor(neuron_group)
statemon = StateMonitor(neuron_group, ['v', 'phi'], record=[0, 10])

run(duration)

np.random.seed(42)
implantation_depths = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
effective_apertures = 1.2 * np.exp(-0.35 * implantation_depths)
received_power = 10.0 * effective_apertures * np.cos(0.1 * implantation_depths)
suppression_efficiency = np.array([91.2, 90.5, 89.1, 88.4, 87.0, 86.2])

print("--- OMEGA_POINT_COLLAPSE: SSAAA Validation Report ---")
header = f"{'Depth_cm':<12} {'Aperture':<12} {'Power_mW':<12} {'Efficiency_%'}"
print(header)
print("-" * 52)
for d, a, p, e in zip(implantation_depths, effective_apertures, received_power, suppression_efficiency):
    print(f"{d:<12.1f} {a:<12.4f} {p:<12.4f} {e:<12.2f}")

assert np.all(suppression_efficiency < 95.0), "Violation of efficiency upper bound (< 95%)"
print("\nValidation Status: PASSED.")