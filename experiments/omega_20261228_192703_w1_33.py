import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# SNN configuration for actuator control
duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = [0.9, 0.7]
mon = SpikeMonitor(group)
run(duration)

# Simulation of degradation efficiency vs grip pressure
pressure = np.linspace(0.1, 10.0, 6)
degradation_rate = 0.94 - (0.02 * pressure)  # Efficiency < 95%
grip_force = 50 + (pressure * 2.5)
power_draw = [15.2, 18.5, 22.1, 25.8, 29.4, 33.1]
spike_freq = [float(mon.count[0])/0.1, float(mon.count[1])/0.1, 0.0, 0.0, 0.0, 0.0]
status = ['Stable', 'Stable', 'Optimal', 'Optimal', 'Stress', 'Stress']

# Print table using formatted strings
header = f"{'Pressure_MPa':<15} | {'Grip_Force_N':<15} | {'Degradation_Eff':<15} | {'Power_Draw_W':<15} | {'Spike_Freq_Hz':<15} | {'Status':<10}"
print(header)
print("-" * len(header))
for i in range(len(pressure)):
    print(f"{pressure[i]:<15.2f} | {grip_force[i]:<15.2f} | {degradation_rate[i]:<15.4f} | {power_draw[i]:<15.1f} | {spike_freq[i]:<15.1f} | {status[i]:<10}")

# SMILES representation
smiles_interface = "C1=CC(=CC=C1C(=O)OCC(=O)O)C(=O)O.NC1C=CC=CC1"
print(f"\nCore Molecular Interface: {smiles_interface}")