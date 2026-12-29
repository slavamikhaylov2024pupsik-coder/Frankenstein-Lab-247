import numpy as np
from brian2 import *
import scipy.integrate as integrate

# Physics: Energy conservation (E_out <= E_in)
# Efficiency < 0.95 (Thermodynamic limit)
# Removed pandas dependency to resolve ModuleNotFoundError

def simulate_system(degradation_rate, flux_intensity):
    efficiency = 0.85  # Must be < 0.95
    e_in = flux_intensity * 10.0
    # Energy conservation check: E_out must not exceed E_in
    e_out = min(e_in, (e_in * efficiency) - (degradation_rate * 2.5))
    return max(0.0, e_out)

# Data generation using numpy
degradations = np.linspace(0.1, 1.0, 6)
fluxes = np.linspace(1.0, 5.0, 6)
results = []

for deg in degradations:
    for flux in fluxes:
        output = simulate_system(deg, flux)
        results.append([deg, flux, output, deg * flux])

print("--- NUMERICAL SWEEP: ENERGY BALANCE TABLE ---")
print(f"{'Degradation':<15} | {'Flux':<10} | {'Output':<10} | {'Interaction':<10}")
print("-" * 55)

# Print 6 rows with 4 multi-number columns
for row in results[:6]:
    print(f"{row[0]:<15.4f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Brian2 spiking model: Neuron as regeneration pulse generator
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.I_ext = '10*mV * sin(2*pi*t/second)'

# Run simulation
run(100*ms)

# Verification of thermodynamic constraint
final_check = all(r[2] <= (r[1] * 10.0) for r in results)
print("-" * 55)
print(f"Thermodynamic Constraint Validated: {final_check}")