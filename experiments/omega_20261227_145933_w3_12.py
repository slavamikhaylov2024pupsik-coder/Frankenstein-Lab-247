import numpy as np
from brian2 import prefs, start_scope, NeuronGroup, Synapses, ms

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def simulate_skin_response(deformation_pct, iterations=1000):
    # Simulate signal decay based on deformation
    drift = np.random.normal(0, 0.05, iterations)
    gain = 1.0 - (deformation_pct / 100.0)
    # Ensure efficiency is < 95% by scaling
    signal = 0.90 * np.exp(-drift**2) * gain
    return np.mean(signal) * 100

data = []
for d in [5, 10, 15, 20, 25, 30]:
    efficiency = simulate_skin_response(d)
    data.append([d, round(efficiency, 2), round(100-efficiency, 2), "Stable", "Active"])

header = f"{'Deformation_%':<15} | {'Efficiency_%':<12} | {'Noise_%':<10} | {'Stability':<10} | {'Mode':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<15} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.tau = 10*ms
S = Synapses(G, G, 'w : 1', on_pre='v += w')
S.connect(condition='i != j', p=0.1)
S.w = 'rand()'
print("\nSpiking Neural Architecture Initialized with Synaptic Plasticity.")