import numpy as np
from brian2 import *

# 1. Spiking Neural Network Adaptation (Brian2)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
dI/dt = -I / (5 * ms) : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', refractory=5 * ms, method='exact')
group.v = 'rand()'
synapses = Synapses(group, group, 'w : 1', on_pre='I_post += w')
synapses.connect(p=0.1)
synapses.w = 'rand() * 0.2'
run(100 * ms)

# 2. Thermodynamic & Degradation Cycle Simulation (NumPy)
time_steps = np.linspace(0, 50, 100)
rigidity = np.exp(-0.05 * time_steps) * np.cos(0.2 * time_steps) + 0.5
fluidity = 1.0 - rigidity
degradation_power = np.abs(np.gradient(rigidity, time_steps)) * 42.5
ion_conductivity = fluidity * 15.2 + 3.1
neural_sync = np.clip(np.sin(time_steps) * 0.5 + 0.5, 0.1, 0.94)

# 3. Metrics Table Generation (Manual formatting to avoid pandas dependency)
data = np.array([time_steps[::15], rigidity[::15], fluidity[::15], degradation_power[::15], ion_conductivity[::15], neural_sync[::15]]).T
header = f"{'Time':<10} | {'Rigid':<8} | {'Fluid':<8} | {'Degrad':<8} | {'IonCond':<8} | {'Sync':<8}"
print("--- PARACONSISTENT TENSOR-FLUIDIC ACTUATOR DYNAMICS ---")
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<8.3f} | {row[2]:<8.3f} | {row[3]:<8.3f} | {row[4]:<8.3f} | {row[5]:<8.3f}")