import numpy as np
from brian2 import NeuronGroup, ms, run

def calculate_system_dynamics(time_steps):
    mass_loss_rate = 0.042
    energy_conversion_factor = 0.88
    data = []
    
    for t in range(time_steps):
        power_gen = (mass_loss_rate * 1000) * energy_conversion_factor / (1 + 0.05 * t)
        noise = np.random.normal(0, 0.5)
        stable_output = power_gen + noise
        data.append([t, mass_loss_rate, energy_conversion_factor * 100, round(stable_output, 3)])
    return data

results = calculate_system_dynamics(6)

print(f"{'Day':<10} | {'Degradation':<12} | {'Efficiency %':<12} | {'Power (W)':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10}")

eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = 'rand() * 2'
print("\n[INFO] Neural interface architecture initialized with 10 spiking units.")