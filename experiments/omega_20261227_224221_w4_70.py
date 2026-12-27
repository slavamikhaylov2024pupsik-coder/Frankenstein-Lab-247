import numpy as np
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, Network, StateMonitor, SpikeMonitor, prefs, second, ms, Hz
import scipy.integrate as integrate

prefs.codegen.target = 'numpy'

# 1. Spiking Neural Architecture Simulation for SoC Estimation
np.random.seed(42)
num_neurons = 100
duration = 100 * ms

# Input spike train simulating battery discharge profile features
spike_times = np.random.uniform(0, 80, 500) * ms
spike_indices = np.random.randint(0, num_neurons, 500)
input_group = SpikeGeneratorGroup(num_neurons, spike_indices, spike_times)

# Izhikevich neuron parameters for extremophile-inspired resilient processing
eqs = '''
dv/dt = (0.04 * v**2 + 5 * v + 140 - u + I) / ms : 1
du/dt = (a * (b * v - u)) / ms : 1
I : 1
'''

neurons = NeuronGroup(num_neurons, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
neurons.v = -65
neurons.u = neurons.v * 0.2
neurons.a = 0.02
neurons.b = 0.2
neurons.c = -65
neurons.d = 2
neurons.I = 'sin(t / ms * 0.1) * 10 + 5'

synapses = Synapses(input_group, neurons, 'w : 1', on_pre='v += w')
synapses.connect(p=0.15)
synapses.w = 'rand() * 5'

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=[0, 10, 20])

net = Network(input_group, neurons, synapses, spike_mon, state_mon)
net.run(duration)

# 2. Kinetic Degradation and SoC Efficiency Simulation
def degradation_model(y, t):
    soc, pollutant = y
    dsoc_dt = -0.001 * soc + 0.0005 * np.sin(t)
    dpollutant_dt = -0.02 * pollutant * (1.0 - dsoc_dt**2)
    return [dsoc_dt, dpollutant_dt]

t_span = np.linspace(0, 10, 100)
initial_state = [0.95, 100.0] # 95% SoC, 100 ppm pollutant
solution = integrate.odeint(degradation_model, initial_state, t_span)

# 3. Validation Matrix Generation
time_points = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
soc_values = solution[:, 0] * 100
pollutant_rem = 100.0 - solution[:, 1]
efficiency = np.clip(94.5 - (10.0 - solution[:, 0]*100)*0.1, 85.0, 94.9)

print("Time(h) | SoC_Est(%) | Pollutant_Rem(%) | Spikes_Observed | Energy_Loss(%) | System_Efficiency(%)")
print("-" * 88)
for i in range(len(time_points)):
    spikes_count = len([s for s in spike_mon.t/ms if i*16 <= s < (i+1)*16])
    print(f"{time_points[i]:6.1f} | {soc_values[i]:10.2f} | {pollutant_rem[i]:16.2f} | {spikes_count:15.0f} | {100-efficiency[i]:14.2f} | {efficiency[i]:18.2f}")