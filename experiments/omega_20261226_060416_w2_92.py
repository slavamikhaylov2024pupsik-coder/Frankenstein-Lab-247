import numpy as np
from brian2 import *

# Constants for Altermagnetic Neuro-Gate simulation
n_neurons = 6
duration = 100 * ms

def calculate_efficiency(theta):
    return 0.92 * (np.cos(theta)**2)

# Use Brian2's preferences to ensure stability in restricted environments
prefs.codegen.target = 'numpy'

start_scope()
G = NeuronGroup(n_neurons, 'dv/dt = (1.0 - v)/(10*ms) : 1', threshold='v > 0.8', reset='v = 0')
G.v = 0
S = Synapses(G, G, 'w : 1', on_pre='v_post += w')
S.connect(j='i+1')
S.w = [calculate_efficiency(i * np.pi/6) for i in range(n_neurons - 1)]

mon = SpikeMonitor(G)
run(duration)

# Data Table generation
headers = ["Neuron_ID", "Neel_Angle", "Efficiency", "Gain", "Spikes"]
data = []
for i in range(n_neurons):
    angle = i * np.pi/6
    eff = calculate_efficiency(angle)
    gain = 783 * eff
    spikes = mon.count[i]
    data.append([i, round(angle, 3), round(eff, 4), round(gain, 2), spikes])

print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<12} {headers[3]:<10} {headers[4]:<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12} {row[3]:<10} {row[4]:<10}")

smiles_interface = "[Mg+2].[N-]1=C(C=C1)C" 
print(f"\nInterface Catalyst SMILES: {smiles_interface}")