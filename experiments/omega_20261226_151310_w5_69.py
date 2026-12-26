import numpy as np
from brian2 import *

# Reset Brian2 scope to avoid initialization errors
start_scope()

# Parameters
plastic_concentrations = np.linspace(10, 100, 6)
degradation_rate = 0.05
efficiency_base = 0.82  # Efficiency < 95%

def calculate_stability(conc):
    return efficiency_base * (1 - np.exp(-0.02 * conc))

# Neural simulation
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v>1', reset='v=0')
neurons.I = np.linspace(0.2, 1.2, 6)
run(10*ms)

# Data collection
data = {
    "Conc": plastic_concentrations,
    "Degradation": [degradation_rate * (1 + 0.05*i) for i in range(6)],
    "Voltage": np.array(neurons.v) * 100,
    "Stability": [calculate_stability(c) for c in plastic_concentrations]
}

# Print table
header = f"{'Conc(mg/L)':<12} | {'Degradation':<12} | {'Voltage(mV)':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Conc'][i]:<12.2f} | {data['Degradation'][i]:<12.4f} | {data['Voltage'][i]:<12.4f} | {data['Stability'][i]:<10.4f}")

print(f"\nSimulation Efficiency: {efficiency_base * 100:.1f}%")