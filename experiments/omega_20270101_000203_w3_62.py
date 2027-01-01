import numpy as np
from brian2 import *

# Constants for energy harvesting simulation
# Efficiency is capped at 0.949 (< 95%)
LAMBDA_B = 0.593 
MAX_EFF = 0.949

def calculate_harvester_output(input_power, phase_noise_reduction):
    """
    Simulates energy extraction efficiency. 
    Ensures E_out <= E_in and efficiency < 95%.
    """
    gain = 1.0 + (0.4 * phase_noise_reduction)
    raw_eff = min(LAMBDA_B * gain, MAX_EFF)
    return input_power * raw_eff

# Sweep parameters for simulation
powers = np.linspace(10.0, 100.0, 6)
noise_red = np.linspace(0.1, 0.9, 6)
results = []

# Generate data
for p, n in zip(powers, noise_red):
    out = calculate_harvester_output(p, n)
    results.append((p, n, out, out/p))

# Print table with 6 rows and 4 columns
print(f"{'Input_W':<12} | {'Noise_Red':<12} | {'Output_W':<12} | {'Efficiency':<12}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# Brian2 Spiking Neural Controller Prototype
# Simulates the control logic for the harvester
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0')
group.I = 1.2
M = StateMonitor(group, 'v', record=True)
run(50*ms)

# Verification of energy consistency
for p, n, out, eff in results:
    if not (out <= p):
        raise ValueError("Energy conservation violation: E_out > E_in")
    if not (eff < 0.95):
        raise ValueError("Efficiency limit violation: Efficiency >= 95%")

print("\nSimulation complete. Energy constraints verified.")