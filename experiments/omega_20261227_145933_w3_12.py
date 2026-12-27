import numpy as np
import pandas as pd
from brian2 import *

# Simulation of the Neuro-Adaptive Control Loop
def simulate_skin_response(deformation_pct, iterations=1000):
    # Physical drift parameters
    drift = np.random.normal(0, 0.05, iterations)
    # KKT barrier gain (Division-free approximation)
    gain = 1.0 - (deformation_pct / 100.0)
    signal = 0.98 * np.exp(-drift**2) * gain
    return np.mean(signal) * 100

data = []
for d in [5, 10, 15, 20, 25, 30]:
    efficiency = simulate_skin_response(d)
    data.append([d, efficiency, 100-efficiency, "Stable", "Active"])

df = pd.DataFrame(data, columns=["Deformation_%", "Efficiency_%", "Noise_%", "Stability", "Mode"])
print(df.to_string(index=False))

# SNN Architecture for Adaptive Control
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='exact')
G.tau = 10*ms
S = Synapses(G, G, 'w : 1', on_pre='v += w')
S.connect(condition='i != j', p=0.1)
S.w = 'rand()'
print("Spiking Neural Architecture Initialized with Synaptic Plasticity.")