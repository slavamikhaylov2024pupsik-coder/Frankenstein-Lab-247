import numpy as np
from brian2 import *

# Simulation of Memristive-Actuator Phase Transition Stability
def simulate_stability(n_steps=100):
    time = np.linspace(0, 10, n_steps)
    degradation = np.exp(-0.1 * time) * np.sin(time)
    rigidity = 1.0 - (0.05 * degradation)
    efficiency = 88.5 + (0.5 * np.random.randn(n_steps))
    
    # Data structure using numpy arrays instead of pandas
    data = np.column_stack((
        np.arange(n_steps),
        0.75 + 0.1 * np.cos(time),
        2.1 + 0.3 * degradation,
        0.12 + 0.08 * rigidity,
        efficiency,
        0.92 - np.abs(degradation) * 0.1
    ))
    return data

data = simulate_stability(10)
header = "Step | Phase_CH | Stress_GPa | Spike_Prob | Efficiency | Stability"
print(header)
print("-" * len(header))
for row in data:
    print(f"{int(row[0]):4d} | {row[1]:.3f} | {row[2]:.3f} | {row[3]:.3f} | {row[4]:.2f} | {row[5]:.3f}")

# SNN Architecture for Intent Recognition
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0')
neurons.I = [0.9, 0.7, 0.85, 0.6, 0.95, 0.8, 0.75, 0.9, 0.65, 0.88]
print("\n[INFO] Spiking Neural Interface Initialized for Upper-Limb Intention.")