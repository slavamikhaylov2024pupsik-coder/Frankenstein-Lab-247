import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Energy Harvesting Model
EFFICIENCY = 0.85
VOLTAGE_PER_BOND = 0.12 

def simulate_cycle(load_history):
    # E_out <= E_in (Energy conservation)
    degradation_rate = np.diff(load_history, prepend=0)
    degradation_rate = np.clip(degradation_rate, 0, None)
    energy_in = np.sum(load_history)
    energy_harvested = EFFICIENCY * np.sum(degradation_rate * VOLTAGE_PER_BOND)
    return min(energy_harvested, energy_in)

# Spiking Neural Network (LIF) to process structural failure signals
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - 0*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.I = 15*mV

# Simulation execution
monitor = StateMonitor(group, 'v', record=True)
run(100*ms)

# Data generation for table
time_steps = np.linspace(0, 100, 6)
v_vals = monitor.v[0][::20]
e_vals = [simulate_cycle(np.random.rand(5)) for _ in range(6)]
eff_vals = [EFFICIENCY * 100 for _ in range(6)]

print(f"{'Time(ms)':<12} | {'Voltage(mV)':<12} | {'Energy(J)':<12} | {'Eff(%)':<12}")
print("-" * 55)
for i in range(6):
    print(f"{time_steps[i]:<12.2f} | {v_vals[i]/mV:<12.4f} | {e_vals[i]:<12.4f} | {eff_vals[i]:<12.2f}")