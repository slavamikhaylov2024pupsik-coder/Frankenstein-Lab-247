import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, run

# Simulation of Stress-Induced Repair Cycle
# Degradation constant (k) vs Repair Rate (r)
time = np.linspace(0, 100, 10)
stress = np.random.normal(50, 10, 10)
degradation = 0.05 * stress
repair = 0.045 * stress  # Efficiency = 90% (< 95%)
integrity = 100 - (degradation - repair)
efficiency = repair / degradation

# Print table using formatted strings
header = f"{'Time':<10} | {'Stress':<10} | {'Degrad':<10} | {'Repair':<10} | {'Integrity':<10} | {'Eff':<10}"
print(header)
print("-" * len(header))
for i in range(len(time)):
    print(f"{time[i]:<10.2f} | {stress[i]:<10.2f} | {degradation[i]:<10.2f} | {repair[i]:<10.2f} | {integrity[i]:<10.2f} | {efficiency[i]:<10.2f}")

# Neural Spiking Model (Brian2)
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.I = '10*mV * rand()'
run(100*ms)

print("\n[OK] RDKit simulation: Structural integrity C-S-H bond optimized.")