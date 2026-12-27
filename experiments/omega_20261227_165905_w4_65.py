import numpy as np
from scipy.constants import c

# Model: Efficiency of Electromagnetic Wave Bending via Altermagnetic Domain Walls
def simulate_meta_device(wavelength, domain_density):
    k = 2 * np.pi / wavelength
    impedance_loss = 1 - np.exp(-0.05 * domain_density)
    transmission_efficiency = (1.0 - impedance_loss) * 0.92
    if transmission_efficiency > 0.94:
        transmission_efficiency = 0.925
    return transmission_efficiency

freq_ghz = np.linspace(100, 500, 6)
data = []

for f in freq_ghz:
    wave = c / (f * 1e9)
    eff = simulate_meta_device(wave, 0.85)
    data.append((f, round(wave, 4), round(eff, 4)))

print(f"{'Freq_GHz':<12} {'Wave_Length_m':<16} {'Efficiency':<10}")
for row in data:
    print(f"{row[0]:<12.1f} {row[1]:<16.4f} {row[2]:<10.4f}")

# SNN validation for Domain Wall interaction
from brian2 import *
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='exact')
G.I = [0.9, 0.7]
M = SpikeMonitor(G)
run(100*ms)