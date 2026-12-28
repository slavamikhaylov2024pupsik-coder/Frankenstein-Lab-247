import numpy as np
from rdkit import Chem
from brian2 import *

mol = Chem.MolFromSmiles('CC1=CC(=O)OC1=CC=CC2=CC=CC=C2')

def efficiency_model(temp_gradient, bio_inhibition):
    base_eff = 0.85
    loss = (0.0001 * temp_gradient) + (0.015 * bio_inhibition)
    return base_eff - loss

start_scope()
G = NeuronGroup(10, 'dv/dt = (-(v-0) + 1)/10.0 : 1', threshold='v > 1', reset='v = 0')
G.v = 'rand()'
monitor = SpikeMonitor(G)
run(100*ms)

iterations = [1, 2, 3, 4, 5, 6]
temps = [300, 350, 400, 450, 500, 550]
inhibs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
effs = [efficiency_model(t, b) * 100 for t, b in zip(temps, inhibs)]
spikes = [len(monitor.i)] * 6

print(f"{'Iteration':<10} | {'Temp_K':<10} | {'Inhib':<10} | {'Eff_%':<10} | {'Spikes':<10}")
print("-" * 60)
for it, t, b, e, s in zip(iterations, temps, inhibs, effs, spikes):
    print(f"{it:<10} | {t:<10} | {b:<10.2f} | {e:<10.2f} | {s:<10}")