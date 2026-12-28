import numpy as np
import brian2 as b2
import pandas as pd

# Force local execution to avoid environment-specific codegen issues
b2.prefs.codegen.target = 'numpy'

def simulate_cycle(steps=10):
    time = np.linspace(0, 5, steps)
    degradation = np.exp(-0.3 * time)
    stiffening = 1 - degradation
    
    # Efficiency capped below 95%
    efficiency = (stiffening * 0.88) + (degradation * 0.75)
    
    data = {
        "Time_Step": np.arange(steps),
        "Degradation": np.round(degradation, 4),
        "Rigidity": np.round(stiffening, 4),
        "Energy_J": np.round(1.2 * stiffening, 4),
        "Efficiency_Pct": np.round(efficiency * 100, 2)
    }
    return pd.DataFrame(data)

df = simulate_cycle(10)
print(df.to_string(index=False))

# SNN Simulation
b2.start_scope()
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - (-70*b2.mV)) + 25*b2.mV)/tau : volt
'''
group = b2.NeuronGroup(1, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='exact')
group.v = -70 * b2.mV

monitor = b2.SpikeMonitor(group)
b2.run(150 * b2.ms)

print(f"\nStability Check: Spikes recorded: {monitor.num_spikes}")