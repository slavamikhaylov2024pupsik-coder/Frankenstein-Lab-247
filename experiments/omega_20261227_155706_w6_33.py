import numpy as np
from brian2 import *

# Parameters for InAs/In(Ga)As QD Phase Shifter
dn_de = 2.2e-4  
v_bias = np.linspace(0.5, 5.0, 6)
efficiency = 0.94 - (0.01 * np.arange(6))

def simulate_bifurcation_gate(v):
    threshold = 2.5
    return 1 if v > threshold else 0

# Print table
header = f"{'Voltage_V':<12} | {'Phase_Shift':<18} | {'Efficiency':<12} | {'Bifurcation':<18}"
print(header)
print("-" * len(header))

for i, v in enumerate(v_bias):
    ps = round(v * dn_de * 1e5, 3)
    eff = round(efficiency[i], 3)
    state = simulate_bifurcation_gate(v)
    print(f"{round(v, 2):<12} | {ps:<18} | {eff:<12} | {state:<18}")

# Neural integration using Brian2
# Note: Brian2 requires explicit unit handling and namespace definition
start_scope()
tau = 10*ms
v_rest_vals = np.array(v_bias) * volt
eqs = '''
dv/dt = (v_rest - v) / tau : volt
v_rest : volt
'''
G = NeuronGroup(6, eqs, method='exact')
G.v_rest = v_rest_vals

# Run simulation for a short duration to verify integration
run(1*ms)
print(f"\nNeural Integration Check (Final Voltages): {G.v[:3]}")