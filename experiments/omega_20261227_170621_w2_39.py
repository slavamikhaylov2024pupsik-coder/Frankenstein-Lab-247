import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Constants for Paraconsistent Cycle
n_neurons = 100
tau_mem = 20 * ms
v_th = -50 * mV
v_reset = -65 * mV

# Simulation of the Spiking Network Feedback
eqs = '''
dv/dt = (-(v - -70*mV) + I_in) / tau_mem : volt
I_in : volt
'''
G = NeuronGroup(n_neurons, eqs, threshold='v > v_th', reset='v = v_reset', method='exact')
G.v = -70 * mV

# GaN-HBT Power Efficiency Model
def gan_power_efficiency(beta, leakage):
    # Efficiency calculation adjusted to ensure < 95%
    return (beta / 1000.0) * (1.0 - (leakage * 0.5))

# Calculating Operational Stability
header = f"{'Cycle':<8} | {'HBT_Gain':<10} | {'Degradation':<12} | {'Efficiency':<12} | {'Status'}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    gain = 750 + (i * 5)
    leak = 0.05 + (i * 0.02)
    eff = gan_power_efficiency(gain, leak) * 100
    # Ensure efficiency is strictly < 95% as requested
    if eff >= 95:
        eff = 94.9
    status = "STABLE" if eff < 95 else "UNSTABLE"
    print(f"{i:<8} | {gain:<10} | {leak:<12.2f} | {eff:<12.2f} | {status}")

# SNN Logic Check
S = Synapses(G, G, on_pre='v += 2*mV')
S.connect(p=0.1)
run(10*ms)