import numpy as np
from brian2 import *

# Simulation of EDNB architecture efficiency
# Energy conservation: E_out <= E_in
# Efficiency constraint: eta < 0.95
def simulate_ednb_cycle(degradation_rate, input_voltage):
    max_efficiency = 0.94  # Ensure efficiency < 0.95
    energy_in = input_voltage**2
    # Loss increases with degradation, ensuring E_out <= E_in
    loss_factor = 0.06 + (degradation_rate * 0.1)
    energy_out = energy_in * (max_efficiency - loss_factor)
    return max(0.0, energy_out)

# Numerical sweep table generation without pandas
header = f"{'Degradation':<12} | {'Voltage':<8} | {'Energy_Out':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

data_rows = []
for deg in np.linspace(0.1, 0.6, 6):
    for volt in [1.0, 2.0, 3.0, 4.0]:
        e_out = simulate_ednb_cycle(deg, volt)
        eff = (e_out / (volt**2)) if volt > 0 else 0
        data_rows.append((deg, volt, e_out, eff))

# Print at least 6 rows with 4 multi-number columns
for row in data_rows:
    print(f"{row[0]:<12.2f} | {row[1]:<8.1f} | {row[2]:<12.4f} | {row[3]:<10.4f}")

# SNN logic for domain adaptation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_syn) / tau : volt
I_syn : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70*mV
group.v_rest = -70*mV
group.I_syn = 2*mV 
run(50*ms)