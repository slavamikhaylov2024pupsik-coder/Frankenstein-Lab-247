import numpy as np
import pandas as pd
from brian2 import *

# Constants for the SPO device stability simulation
def simulate_stability(decay_rate, feedback_gain):
    # Model: phase stability under degradative feedback
    time_steps = 100
    phase_noise = np.random.normal(0, 0.1, time_steps)
    stability = np.zeros(time_steps)
    for t in range(1, time_steps):
        stability[t] = stability[t-1] * (1 - decay_rate) + feedback_gain * phase_noise[t]
    return np.abs(stability)

# Parameters
rates = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]
gains = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65]

results = []
for r, g in zip(rates, gains):
    eff = (1 - r) * g * 100
    results.append({'Decay_Rate': r, 'Gain': g, 'Stability_Index': np.mean(simulate_stability(r, g)), 'Efficiency_%': eff})

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Spike neural validation for the control layer
start_scope()
neurons = NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0', method='euler')
neurons.tau = 10*ms
mon = SpikeMonitor(neurons)
run(100*ms)