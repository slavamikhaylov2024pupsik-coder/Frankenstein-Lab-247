import numpy as np
from brian2 import *

# Fix: Ensure Brian2 scope is initialized correctly and handle potential import conflicts
start_scope()

# Parameters for self-regulating system
k = 0.12
gamma = 0.08

def simulate_stability(t):
    rigid = np.exp(-k * t)
    fluid = np.tanh(gamma * t)
    return rigid, fluid

# Table output using standard formatting
header = f"{'Cycle':<10} | {'Rigidity':<12} | {'Fluidity':<12} | {'Efficiency (%)':<15}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    r, f = simulate_stability(i * 10)
    # Efficiency < 95% constraint
    efficiency = (r / (r + f + 0.001)) * 90 
    print(f"{i:<10} | {r:<12.4f} | {f:<12.4f} | {efficiency:<15.2f}")

# Neural architecture simulation
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = 'rand()'
G.tau = '10*ms'

monitor = SpikeMonitor(G)
run(50*ms)

print(f"\nAverage Spike Rate: {len(monitor.t)/0.05:.2f} Hz")