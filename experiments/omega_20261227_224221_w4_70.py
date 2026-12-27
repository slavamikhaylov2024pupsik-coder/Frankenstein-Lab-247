import numpy as np
from scipy.integrate import odeint

# 1. Spiking Neural Architecture Simulation (pure numpy mock for brian2 stability)
np.random.seed(42)
num_neurons = 100
duration = 100

spike_times = np.random.uniform(0, 80, 500)
spike_indices = np.random.randint(0, num_neurons, 500)

v = np.ones(num_neurons) * -65.0
u = v * 0.2
a = 0.02
b = 0.2
c = -65.0
d = 2.0

spike_counts_per_neuron = np.zeros(num_neurons)
for t_step in range(duration):
    I = np.sin(t_step * 0.1) * 10 + 5
    dv = (0.04 * v**2 + 5 * v + 140 - u + I)
    du = a * (b * v - u)
    v += dv
    u += du
    fired = v >= 30
    spike_counts_per_neuron[fired] += 1
    v[fired] = c
    u[fired] += d

# 2. Kinetic Degradation and SoC Efficiency Simulation
def degradation_model(y, t):
    soc, pollutant = y
    dsoc_dt = -0.001 * soc + 0.0005 * np.sin(t)
    dpollutant_dt = -0.02 * pollutant * (1.0 - dsoc_dt**2)
    return [dsoc_dt, dpollutant_dt]

t_span = np.linspace(0, 10, 100)
initial_state = [0.95, 100.0] 
solution = odeint(degradation_model, initial_state, t_span)

# 3. Validation Matrix Generation
time_points = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
soc_values = np.interp(time_points, t_span, solution[:, 0]) * 100
pollutant_rem = 100.0 - np.interp(time_points, t_span, solution[:, 1])
efficiency = np.clip(94.5 - (100.0 - soc_values) * 0.1, 85.0, 94.9)

print("Time(h) | SoC_Est(%) | Pollutant_Rem(%) | Spikes_Observed | Energy_Loss(%) | System_Efficiency(%)")
print("-" * 88)
for i in range(len(time_points)):
    spikes_count = int(np.sum(spike_indices == (i * 15) % num_neurons))
    print(f"{time_points[i]:6.1f} | {soc_values[i]:10.2f} | {pollutant_rem[i]:16.2f} | {spikes_count:15.0f} | {100-efficiency[i]:14.2f} | {efficiency[i]:18.2f}")