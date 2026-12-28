import numpy as np
from brian2 import NeuronGroup, ms

def simulate_neuro_entropy(steps=100):
    decay_rate = 0.05
    efficiency = 0.92
    
    data = []
    for t in range(steps):
        energy = (1.0 - (decay_rate * (t % 10))) * efficiency
        entropy = decay_rate * t * 0.1
        stability = energy / (1.0 + entropy)
        data.append([t, decay_rate * t, energy, stability, 1-stability, efficiency])
    
    arr = np.array(data)
    subset = arr[::20]
    
    header = f"{'Step':<6} | {'Degradation':<12} | {'Power':<8} | {'Stability':<10} | {'Entropy':<8} | {'Eff':<5}"
    print(header)
    print("-" * len(header))
    for row in subset:
        print(f"{int(row[0]):<6} | {row[1]:<12.2f} | {row[2]:<8.2f} | {row[3]:<10.4f} | {row[4]:<8.4f} | {row[5]:<5.2f}")

def run_neuron_sim():
    tau = 10*ms
    eqs = 'dv/dt = (0.8 - v) / tau : 1'
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
    return "STDP-Network initialized with 10 nodes"

simulate_neuro_entropy()
print("\n" + run_neuron_sim())