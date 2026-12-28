import numpy as np
from brian2 import prefs, NeuronGroup, ms, mV, run

# Fix Brian2 preference to avoid potential import/compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Model: Self-healing efficiency vs Strain cycles
# Logic: Efficiency decreases as entropy accumulates in the matrix
cycles = np.arange(1, 7)
efficiency = 94.0 - (0.8 * cycles) + (np.random.normal(0, 0.2, 6))
stress_load = [10.5, 22.3, 34.8, 48.2, 61.5, 75.0]
degradation_rate = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
status = ["Active", "Active", "Active", "Active", "Active", "Active"]

# Print table using formatted strings
header = f"{'Cycle_ID':<10} | {'Eff_Pct':<10} | {'Load_MPa':<10} | {'Deg_Rate':<10} | {'Status':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{cycles[i]:<10} | {efficiency[i]:<10.2f} | {stress_load[i]:<10.1f} | {degradation_rate[i]:<10.2f} | {status[i]:<10}")

# Neural spiking simulation (Integrate-and-Fire for sensor trigger)
tau = 10*ms
eqs = '''
dv/dt = (-(v-60*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > 70*mV', reset='v = 60*mV', method='exact')
group.I = 15*mV
run(50*ms)