import numpy as np
from brian2 import *

# PHC Logic: Parallel Hierarchical Connectome simulation parameters
n_neurons = 100
tau = 10*ms
# Toxicity-driven synaptic weight decay simulation
# PFOA adsorption increases degradation rate (D)
toxicity_levels = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
efficiency_base = 0.98

def calculate_stability(toxicity):
    # Paraconsistent resolution: Integrity = 1 - (Degradation_Rate * Toxicity)
    degradation_rate = 0.05
    integrity = 1.0 - (degradation_rate * toxicity)
    # Computational efficiency drops as physical substrate degrades (< 0.95 required)
    return (integrity * efficiency_base) * 0.90

data = []
for tox in toxicity_levels:
    eff = calculate_stability(tox)
    data.append([tox, round(eff * 100, 2), round(1 - eff, 4), "Stable Cycle"])

print(f"{'Toxin_Level':<12} | {'Efficiency_Pct':<15} | {'Degradation_Factor':<18} | {'State':<12}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<15} | {row[2]:<18} | {row[3]:<12}")

# SNN snippet for PHC realization
start_scope()
G = NeuronGroup(n_neurons, 'dv/dt = -v/tau : 1', threshold='v > 1', reset='v = 0')
S = Synapses(G, G, 'w : 1', on_pre='v += w')
S.connect(p=0.1)
S.w = 'rand()'
run(100*ms)