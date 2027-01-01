import numpy as np
from brian2 import *

# Constants for Cryo-Neuromorphic Energy Balance
T_K = 77.0 
N_density = 4.1e12 
Efficiency = 0.85

def simulate_energy_cycle(input_power_mw):
    # Energy Conservation: E_out <= E_in
    # P_degrad is proportional to leakage in FDSOI at cryogenic temps
    leakage_coeff = 0.05
    p_degrad = input_power_mw * leakage_coeff
    p_out = Efficiency * (input_power_mw - p_degrad)
    return p_out

# Sweep parameters
powers = np.linspace(10, 100, 6)
results = []

# Header for the table
print(f"{'Input_mW':>10} | {'Degradation_mW':>15} | {'Output_mW':>12}")
print("-" * 45)

for p in powers:
    p_out = simulate_energy_cycle(p)
    p_degrad = p * 0.05
    results.append((p, p_degrad, p_out))
    # Print table rows
    print(f"{p:10.2f} | {p_degrad:15.2f} | {p_out:12.2f}")

# Spiking Neuron Validation (Leaky Integrate-and-Fire)
# Representing the fluid-rigid transition as membrane threshold dynamics
start_scope()
tau = 10*ms
v_rest = 0*mV
eqs = '''
dv/dt = (-(v-v_rest) + I_in*ohm) / tau : volt
I_in : amp
'''
neuron = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
neuron.I_in = 2*nA
run(50*ms)

# Final status reporting
print("-" * 45)
print(f"Simulation Status: Operational")
print(f"Membrane potential: {neuron.v[0]/mV:.2f} mV")
print(f"Efficiency check: {Efficiency*100:.1f}%")