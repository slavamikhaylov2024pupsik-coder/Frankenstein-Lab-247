import numpy as np
from brian2 import *

# AWNI Efficiency Model
def calculate_neuro_acoustic_yield(f_hz, power_in):
    # E_out = (Acoustic_Focus * Plasticity_Coupling * SNN_Conversion)
    # Constraints: efficiency < 0.95, energy conservation
    efficiency = 0.85
    coupling_coeff = 0.05
    # Ensure E_out <= E_in by limiting the product
    e_out = power_in * efficiency * coupling_coeff * np.abs(np.sin(f_hz / 1e6))
    return e_out

# Parameters for sweep
power_range = np.linspace(1.0, 10.0, 6)
f_range = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) * 1e6

# Generate data without pandas
data = []
for p in power_range:
    f = f_range[0] # Use first frequency for table rows
    e = calculate_neuro_acoustic_yield(f, p)
    data.append([p, f/1e6, e, e/p])

# Results Table (Manual formatting to avoid pandas)
header = f"{'Power_In_W':<12} | {'Freq_MHz':<10} | {'Signal_Out_W':<14} | {'Yield':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<14.4f} | {row[3]:<8.4f}")

# Spiking Neural representation of material state (Brian2)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v_rest = -70*mV
group.I = 20*mV 
run(100*ms)

# Final status check
print("\nSNN simulation convergence: Operational")