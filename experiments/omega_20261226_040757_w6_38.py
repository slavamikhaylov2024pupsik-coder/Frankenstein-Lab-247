import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_neural_stress_response(plastic_concentration):
    base_efficiency = 0.94
    decay_factor = 0.05
    effective_efficiency = base_efficiency - (plastic_concentration * decay_factor)
    return max(0.50, effective_efficiency)

concentrations = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
header = f"{'Conc_uM':<10} | {'Efficiency':<12} | {'Latency_ms':<12} | {'Energy_J':<10} | {'State'}"
print(header)
print("-" * len(header))

for c in concentrations:
    eff = simulate_neural_stress_response(c)
    latency = round(10 + (c * 5), 2)
    energy = round(0.1 + (c * 0.02), 4)
    state = "Active" if eff > 0.75 else "Adaptive_Rest"
    print(f"{c:<10.1f} | {eff:<12.4f} | {latency:<12.2f} | {energy:<10.4f} | {state}")

smiles_sensor = "C1=C(C=CS1)C"
print(f"\nTarget Sensor Molecule SMILES: {smiles_sensor}")

# Brian2 simulation block
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.I_ext = 20*mV
run(10*ms)

print(f"\nSNN Simulation initialized for {len(group)} neurons.")
print(f"Final membrane potential mean: {np.mean(group.v):.4f}")