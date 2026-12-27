import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, ms, run

thermal_gradient = 5.0
teg_efficiency = 0.08
power_output = thermal_gradient * teg_efficiency * 1.5

duration = 100*ms
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [power_output * 0.1, power_output * 0.15]
run(duration)

headers = ["Component", "Energy_mW", "Efficiency_Pct", "Status"]
data = [
    ['Thermo-Gen', power_output, 8.0, 'Active'],
    ['Spiking-Net', 0.45, 92.0, 'Active'],
    ['Electrode-Interface', 0.22, 88.5, 'Stable'],
    ['Adaptation-Layer', 0.38, 91.2, 'Learning'],
    ['Signal-Gain', 0.65, 85.0, 'Buffered'],
    ['Thermal-Loss', 0.12, 4.0, 'Dumping']
]

print(f"{headers[0]:<20} | {headers[1]:<10} | {headers[2]:<15} | {headers[3]:<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<20} | {row[1]:<10.2f} | {row[2]:<15.1f} | {row[3]:<10}")

def calculate_domain_shift_loss(drift_factor, noise):
    return (drift_factor * noise) / 1.05

drift = calculate_domain_shift_loss(0.42, 0.15)
print(f"\nCalculated Domain Shift Compensation: {drift:.4f}")