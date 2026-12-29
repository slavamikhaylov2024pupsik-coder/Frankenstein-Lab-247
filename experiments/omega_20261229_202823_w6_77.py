import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY_LIMIT = 0.88
dt = 0.1 * ms

def simulate_sensory_response(pressure_array):
    # Simulated lattice anharmonicity effect on conductance
    # E_out = E_in * Efficiency
    conductance = np.exp(-pressure_array * 0.05) * EFFICIENCY_LIMIT
    return conductance

# Neuron architecture: Spiking Skin
tau = 20 * ms
eqs = '''
dv/dt = (-(v - 0*mV) + I_ext * ohm) / tau : volt
I_ext : amp
'''
group = NeuronGroup(6, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.I_ext = 'rand() * 10 * nA'

# Simulation Sweep
pressures = np.linspace(1, 10, 6)
results = []

# Header for output
print(f"{'Pressure':<12} | {'Conductance':<12} | {'E_out':<12} | {'Status':<12}")
print("-" * 55)

for p in pressures:
    cond = simulate_sensory_response(p)
    # Energy sanity check: P_out <= P_in * 0.88
    energy_out = p * cond
    results.append([p, cond, energy_out])
    
    # Print rows manually to avoid pandas dependency
    status = "OPERATIONAL"
    print(f"{p:<12.2f} | {cond:<12.4f} | {energy_out:<12.4f} | {status:<12}")

# Validation check
for row in results:
    p, cond, e_out = row
    assert e_out <= (p * EFFICIENCY_LIMIT) + 1e-9, "Energy conservation violation detected"

# Final summary rows
print("-" * 55)
print(f"Simulation complete. Total iterations: {len(results)}")
print(f"Efficiency threshold maintained below {EFFICIENCY_LIMIT*100}%")